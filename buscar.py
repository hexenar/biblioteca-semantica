#!/usr/bin/env python3
"""Buscador semántico local para una carpeta de PDFs (EmbeddingGemma vía ONNX, solo CPU).

Uso:
  buscar.py indexar [--biblioteca DIR] [--limite N]
  buscar.py buscar "consulta" [-k 10] [--citas CSV]
  buscar.py grep "palabras" [-k 10] [--citas CSV]
  buscar.py ambos "consulta" [-k 10] [--citas CSV]
"""
import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

# Antes de cualquier import de huggingface_hub: la única red permitida es la descarga del modelo.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

REPO = "onnx-community/embeddinggemma-300m-ONNX"
# q4: en CPU (Apple M2) fue 2.6× más rápido que q8 con resultados equivalentes; el modelo no admite fp16.
ONNX = "onnx/model_q4.onnx"
ARCHIVOS_MODELO = ("tokenizer.json", ONNX, ONNX + "_data")
DIM = 768
MAX_TOKENS = 512
TAM_FRAG = 1200
TRASLAPE = 200
MIN_FRAG = 50  # trozos más cortos (números de página, encabezados) solo meten ruido
LOTE = 1  # medido en CPU: lotes de 4 u 8 fueron más lentos que de uno en uno
GUARDAR_CADA = 20  # PDFs; un indexado completo dura horas y no debe perderse con Ctrl-C

CACHE = Path(os.environ.get("BIBLIOTECA_CACHE", "~/.cache/biblioteca-semantica")).expanduser()

logging.getLogger("pypdf").setLevel(logging.ERROR)


# ---------- texto ----------

def limpiar(texto):
    texto = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", texto)  # palabras partidas al final de renglón
    return re.sub(r"\s+", " ", texto).strip()


def fragmentar(texto, tam=TAM_FRAG, traslape=TRASLAPE):
    """Cortes de ~tam caracteres con traslape; corta en un espacio para no partir palabras."""
    frags, inicio = [], 0
    while inicio < len(texto):
        fin = min(inicio + tam, len(texto))
        if fin < len(texto):
            espacio = texto.rfind(" ", inicio + tam - traslape, fin)
            if espacio > inicio:
                fin = espacio
        trozo = texto[inicio:fin].strip()
        if len(trozo) >= MIN_FRAG:
            frags.append(trozo)
        if fin >= len(texto):
            break
        inicio = max(fin - traslape, inicio + 1)
        espacio = texto.find(" ", inicio, fin)
        if espacio != -1:
            inicio = espacio + 1
    return frags


RUIDO_TITULO = re.compile(
    r"https?:|www\.|doi|©|copyright|downloaded|journal|received|accepted|vol\.|issn|"
    r"elsevier|springer|wiley|licen[cs]e", re.I)


def titulo_de(primera_pagina, archivo):
    for linea in primera_pagina.splitlines()[:40]:
        linea = linea.strip()
        letras = sum(c.isalpha() for c in linea)
        if 20 <= len(linea) <= 200 and letras >= 0.6 * len(linea) and not RUIDO_TITULO.search(linea):
            return linea[:150]
    return Path(archivo).stem.strip()


def clave_pdf(ruta):
    st = ruta.stat()
    return hashlib.sha1(f"{ruta.name}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()


def una_fuente(recursos, vistos=None):
    """Deja un solo /FontFile* por fuente, en memoria: algunos PDF de Cell Press lo traen doble y pypdf no los lee."""
    vistos = set() if vistos is None else vistos
    recursos = recursos.get_object() if recursos is not None else None
    if not recursos or id(recursos) in vistos:
        return
    vistos.add(id(recursos))
    fuentes = recursos["/Font"].get_object().values() if "/Font" in recursos else []
    for f in (x.get_object() for x in fuentes):
        for g in [f] + [x.get_object() for x in f.get("/DescendantFonts", [])]:
            d = g["/FontDescriptor"].get_object() if "/FontDescriptor" in g else {}
            for k in [k for k in ("/FontFile", "/FontFile2", "/FontFile3") if k in d][:-1]:
                del d[k]
    for x in (recursos["/XObject"].get_object().values() if "/XObject" in recursos else []):
        una_fuente(x.get_object().get("/Resources"), vistos)


def extraer(ruta, dir_texto, clave):
    """Texto por página, con caché. Un PDF ilegible devuelve páginas vacías: nunca aborta."""
    cache = dir_texto / f"{clave}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from pypdf import PdfReader
    paginas, crudo1, error = [], "", ""
    try:
        lector = PdfReader(ruta)
        if lector.is_encrypted and not lector.decrypt(""):
            raise ValueError("cifrado con contraseña")
        for n, pagina in enumerate(lector.pages):
            try:
                una_fuente(pagina.get("/Resources"))
                crudo = pagina.extract_text() or ""
            except Exception:
                crudo = ""
            if n == 0:
                crudo1 = crudo
            paginas.append(limpiar(crudo))
    except Exception as e:
        paginas, error = [], f"{type(e).__name__}: {e}"[:200]
    datos = {"archivo": ruta.name, "titulo": titulo_de(crudo1, ruta.name), "paginas": paginas, "error": error}
    if not error:  # un fallo al abrir no se guarda, para reintentarlo en la siguiente corrida
        cache.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    return datos


# ---------- modelo ----------

class Modelo:
    def __init__(self, dir_modelo):
        dir_modelo.mkdir(parents=True, exist_ok=True)
        faltan = [f for f in ARCHIVOS_MODELO if not (dir_modelo / f).exists()]
        if faltan:  # solo se toca la red si falta algo; si ya está, ni se consulta a Hugging Face
            from huggingface_hub import hf_hub_download
            print(f"Descargando el modelo {REPO} (~220 MB, una sola vez)...", flush=True)
            for f in faltan:
                # local_dir y no cache_dir: onnxruntime rechaza el .onnx_data si es un enlace a blobs/
                hf_hub_download(REPO, f, local_dir=dir_modelo)
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(dir_modelo / "tokenizer.json"))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.enable_padding(pad_id=self.tok.token_to_id("<pad>"), pad_token="<pad>")
        self.sesion = ort.InferenceSession(str(dir_modelo / ONNX), providers=["CPUExecutionProvider"])

    def __call__(self, textos):
        salida = np.zeros((len(textos), DIM), dtype=np.float32)
        for j in range(0, len(textos), LOTE):
            cod = self.tok.encode_batch(textos[j:j + LOTE])
            entradas = {
                "input_ids": np.array([c.ids for c in cod], dtype=np.int64),
                "attention_mask": np.array([c.attention_mask for c in cod], dtype=np.int64),
            }
            salida[j:j + LOTE] = self.sesion.run(["sentence_embedding"], entradas)[0]
        return normalizar_l2(salida)


def normalizar_l2(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def texto_documento(titulo, fragmento):
    return f"title: {titulo or 'none'} | text: {fragmento}"


def texto_consulta(consulta):
    return f"task: search result | query: {consulta}"


# ---------- índice ----------

def rutas(cache):
    # Un índice por variante del modelo: cambiar ONNX nunca mezcla vectores incompatibles.
    return cache / "texto", cache / f"indice-{Path(ONNX).stem}"


def cargar_indice(dir_indice):
    if not (dir_indice / "documentos.json").exists():
        return {}, [], np.zeros((0, DIM), dtype=np.float32)
    docs = json.loads((dir_indice / "documentos.json").read_text(encoding="utf-8"))
    frags = json.loads((dir_indice / "fragmentos.json").read_text(encoding="utf-8"))
    vecs = np.load(dir_indice / "vectores.npy")
    return docs, frags, vecs


def guardar_indice(dir_indice, docs, frags, vecs):
    # Escribir aparte y renombrar: si se corta a la mitad, el índice anterior queda intacto.
    dir_indice.mkdir(parents=True, exist_ok=True)
    np.save(dir_indice / "vectores.tmp.npy", vecs)
    (dir_indice / "fragmentos.tmp").write_text(json.dumps(frags, ensure_ascii=False), encoding="utf-8")
    (dir_indice / "documentos.tmp").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    os.replace(dir_indice / "vectores.tmp.npy", dir_indice / "vectores.npy")
    os.replace(dir_indice / "fragmentos.tmp", dir_indice / "fragmentos.json")
    os.replace(dir_indice / "documentos.tmp", dir_indice / "documentos.json")


def listar_pdfs(biblioteca):
    return sorted(
        (p for p in biblioteca.iterdir()
         if p.is_file() and p.suffix.lower() == ".pdf"
         and ".bak" not in p.name.lower() and not p.name.startswith(".")),
        key=lambda p: p.name)


def indexar(biblioteca, cache, modelo, limite=None, guardar_cada=GUARDAR_CADA):
    """Incremental: solo procesa PDFs nuevos o cambiados y quita los que ya no están.
    `limite` acota qué PDFs se procesan en esta corrida, no borra lo ya indexado."""
    t0 = time.time()
    dir_texto, dir_indice = rutas(cache)
    dir_texto.mkdir(parents=True, exist_ok=True)
    pdfs = listar_pdfs(biblioteca)
    claves = {p.name: clave_pdf(p) for p in pdfs}

    docs, frags, vecs = cargar_indice(dir_indice)
    fuera = {a for a, d in docs.items() if claves.get(a) != d["clave"]}
    quitados = sum(1 for a in fuera if a not in claves)
    if fuera:
        conservar = np.array([f["archivo"] not in fuera for f in frags], dtype=bool)
        frags = [f for f, c in zip(frags, conservar) if c]
        vecs = vecs[conservar] if len(conservar) else vecs
        for a in fuera:
            del docs[a]

    # Caché de texto huérfana (PDF borrado o cambiado).
    vigentes = set(claves.values())
    for f in dir_texto.glob("*.json"):
        if f.stem not in vigentes:
            f.unlink()

    objetivo = pdfs[:limite] if limite else pdfs
    # Los que no se pudieron abrir se reintentan (p. ej., cifrado AES tras instalar `cryptography`).
    pendientes = [p for p in objetivo if p.name not in docs or docs[p.name].get("error")]
    bloques, nuevos_frags = [vecs], 0
    sin_texto = []

    def guardar():
        nonlocal bloques
        todo = np.concatenate(bloques) if len(bloques) > 1 else bloques[0]
        bloques = [todo]
        guardar_indice(dir_indice, docs, frags, todo.astype(np.float32))

    try:
        for i, p in enumerate(pendientes, 1):
            t = time.time()
            datos = extraer(p, dir_texto, claves[p.name])
            textos, meta = [], []
            for n, pagina in enumerate(datos["paginas"], 1):
                for trozo in fragmentar(pagina):
                    textos.append(texto_documento(datos["titulo"], trozo))
                    meta.append({"archivo": p.name, "pagina": n, "texto": trozo})
            estado = "ok" if textos else "sin texto"
            if textos:
                bloques.append(modelo(textos))
                frags.extend(meta)
                nuevos_frags += len(textos)
            else:
                sin_texto.append(p.name)
            docs[p.name] = {"clave": claves[p.name], "titulo": datos["titulo"], "estado": estado,
                            "fragmentos": len(textos), "error": datos.get("error", "")}
            nota = f"{len(textos)} fragmentos" if textos else f"SIN TEXTO {datos.get('error', '')}".strip()
            print(f"[{i}/{len(pendientes)}] {p.name} · {nota} · {time.time() - t:.1f} s", flush=True)
            if i % guardar_cada == 0:
                guardar()
    except KeyboardInterrupt:
        guardar()
        print("\nInterrumpido: lo procesado quedó guardado; vuelve a correr indexar para seguir.")
        raise SystemExit(130)
    guardar()

    total = time.time() - t0
    resumen = {
        "pdfs": len(docs), "procesados": len(pendientes), "quitados": quitados,
        "fragmentos": len(frags), "fragmentos_nuevos": nuevos_frags,
        "sin_texto": sorted(a for a, d in docs.items() if d["estado"] == "sin texto"),
        "sin_texto_nuevos": sin_texto, "segundos": total,
        "frag_por_seg": nuevos_frags / total if total else 0.0,
    }
    return resumen


# ---------- búsqueda ----------

def agrupar(puntajes, frags, k):
    """Top-k por documento: puntaje del documento = su mejor fragmento."""
    mejor = {}
    for i in np.argsort(-puntajes, kind="stable"):
        a = frags[i]["archivo"]
        if a not in mejor:
            mejor[a] = int(i)
            if len(mejor) == k:
                break
    return [(a, float(puntajes[i]), i) for a, i in mejor.items()]


def plegar(texto):
    """Minúsculas y sin acentos, con el mapa de cada carácter plegado a su posición original."""
    salida, mapa = [], []
    for pos, c in enumerate(texto):
        for d in unicodedata.normalize("NFKD", c).casefold():
            if not unicodedata.combining(d):
                salida.append(d)
                mapa.append(pos)
    return "".join(salida), mapa


def coincidencias(texto, consulta):
    """Posiciones (en el texto original) de la consulta literal, sin mayúsculas ni acentos."""
    aguja = plegar(re.sub(r"\s+", " ", consulta).strip())[0]
    if not aguja:
        return []
    pajar, mapa = plegar(texto)
    posiciones, i = [], pajar.find(aguja)
    while i != -1:
        posiciones.append(mapa[i])
        i = pajar.find(aguja, i + len(aguja))
    return posiciones


def nfc(nombre):
    # macOS suele guardar los nombres descompuestos (NFD) y un CSV los trae compuestos, o al revés.
    return unicodedata.normalize("NFC", nombre)


def cargar_citas(ruta):
    """CSV opcional con columnas `archivo`, `cita_vancouver` y, si se quiere, `aviso`
    (p. ej. «RETIRADO, no citar»). Devuelve {archivo en NFC: (cita, aviso)}."""
    if not ruta:
        return {}
    citas = {}
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        for fila in csv.DictReader(f):
            archivo = fila.get("archivo") or ""
            cita, aviso = ((fila.get(c) or "").strip() for c in ("cita_vancouver", "aviso"))
            if archivo and (cita or aviso):
                citas.setdefault(nfc(archivo), (cita, aviso))
    return citas


def mostrar(n, marcador, archivo, pagina, citas, extracto):
    cita, aviso = citas.get(nfc(archivo), ("", ""))
    print(f"{n:>2}. {marcador}  {archivo}  (p. {pagina})")
    if aviso:
        print(f"    ⚠ {aviso}")
    if cita:
        print(f"    {cita}")
    print(f"    «{extracto}»\n")


def recorte(texto, centro=0, largo=200):
    inicio = max(0, centro - largo // 3)
    trozo = texto[inicio:inicio + largo].strip()
    return ("…" if inicio else "") + trozo + ("…" if inicio + largo < len(texto) else "")


def semantica(consulta, k, cache):
    """[(archivo, puntaje, página, extracto)] de los k mejores documentos por significado."""
    _, dir_indice = rutas(cache)
    docs, frags, vecs = cargar_indice(dir_indice)
    if not frags:
        sys.exit("No hay índice: corre primero `buscar.py indexar`.")
    q = Modelo(cache / "modelo")([texto_consulta(consulta)])[0]
    return [(archivo, puntaje, frags[i]["pagina"], recorte(frags[i]["texto"]))
            for archivo, puntaje, i in agrupar(vecs @ q, frags, k)]


def literal(consulta, cache):
    """[(coincidencias, archivo, página, extracto)] de todos los documentos con la consulta literal."""
    dir_texto, dir_indice = rutas(cache)
    docs, _, _ = cargar_indice(dir_indice)
    if not docs:
        sys.exit("No hay índice: corre primero `buscar.py indexar`.")
    resultados = []
    for archivo, d in docs.items():
        cache_txt = dir_texto / f"{d['clave']}.json"
        if not cache_txt.exists():
            continue
        paginas = json.loads(cache_txt.read_text(encoding="utf-8"))["paginas"]
        total, mejor = 0, None  # mejor = (n coincidencias, página, posición de la primera)
        for n, pagina in enumerate(paginas, 1):
            pos = coincidencias(pagina, consulta)
            total += len(pos)
            if pos and (mejor is None or len(pos) > mejor[0]):
                mejor = (len(pos), n, pos[0])
        if total:
            resultados.append((total, archivo, mejor[1], recorte(paginas[mejor[1] - 1], mejor[2])))
    resultados.sort(key=lambda r: (-r[0], r[1]))
    return resultados


def combinar(sem, lit, k):
    """Junta las dos búsquedas: primero lo que sale en ambas, luego lo solo semántico y
    al final lo solo literal (hasta k de cada grupo). Devuelve [(marcador, archivo, página, extracto)]."""
    coinc = {archivo: total for total, archivo, _, _ in lit}
    en_sem = {archivo for archivo, _, _, _ in sem}
    ambas = [(f"{p:.3f} + {coinc[a]} coinc.", a, pag, ext) for a, p, pag, ext in sem if a in coinc]
    solo_sem = [(f"{p:.3f}", a, pag, ext) for a, p, pag, ext in sem if a not in coinc]
    solo_lit = [(f"{t} coinc.", a, pag, ext) for t, a, pag, ext in lit if a not in en_sem][:k]
    return ambas + solo_sem + solo_lit


def cmd_buscar(consulta, k, cache, citas):
    for n, (archivo, puntaje, pagina, extracto) in enumerate(semantica(consulta, k, cache), 1):
        mostrar(n, f"{puntaje:.3f}", archivo, pagina, citas, extracto)


def cmd_grep(consulta, k, cache, citas):
    resultados = literal(consulta, cache)
    if not resultados:
        print("Sin coincidencias literales.")
    for n, (total, archivo, pagina, extracto) in enumerate(resultados[:k], 1):
        mostrar(n, f"{total} coinc.", archivo, pagina, citas, extracto)


def cmd_ambos(consulta, k, cache, citas):
    filas = combinar(semantica(consulta, k, cache), literal(consulta, cache), k)
    for n, (marcador, archivo, pagina, extracto) in enumerate(filas, 1):
        mostrar(n, marcador, archivo, pagina, citas, extracto)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Buscador semántico local para una carpeta de PDFs.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("indexar", help="indexa PDFs nuevos o cambiados")
    pi.add_argument("--biblioteca", help="carpeta de PDFs (o variable BIBLIOTECA_DIR)")
    pi.add_argument("--limite", type=int, help="procesa solo los primeros N PDFs en orden alfabético")
    for nombre, ayuda in (("buscar", "búsqueda semántica"), ("grep", "búsqueda literal (línea base)"),
                          ("ambos", "las dos juntas: primero lo que sale en ambas")):
        p = sub.add_parser(nombre, help=ayuda)
        p.add_argument("consulta")
        p.add_argument("-k", type=int, default=10)
        p.add_argument("--citas", help="CSV con archivo,cita_vancouver (o variable BIBLIOTECA_CITAS)")
    a = ap.parse_args(argv)

    if a.cmd == "indexar":
        dir_bib = a.biblioteca or os.environ.get("BIBLIOTECA_DIR")
        if not dir_bib:
            sys.exit("Falta la carpeta de PDFs: usa --biblioteca DIR o la variable BIBLIOTECA_DIR.")
        biblioteca = Path(dir_bib).expanduser()
        if not biblioteca.is_dir():
            sys.exit(f"No existe la carpeta: {biblioteca}")
        r = indexar(biblioteca, CACHE, Modelo(CACHE / "modelo"), a.limite)
        print(f"\nPDFs en el índice: {r['pdfs']} (procesados ahora: {r['procesados']}, quitados: {r['quitados']})")
        print(f"Fragmentos: {r['fragmentos']} (nuevos: {r['fragmentos_nuevos']})")
        print(f"Sin texto: {len(r['sin_texto'])}" + "".join(f"\n  - {x}" for x in r["sin_texto"]))
        print(f"Tiempo total: {r['segundos']:.1f} s · {r['frag_por_seg']:.2f} fragmentos/segundo")
    else:
        citas = cargar_citas(a.citas or os.environ.get("BIBLIOTECA_CITAS"))
        {"buscar": cmd_buscar, "grep": cmd_grep, "ambos": cmd_ambos}[a.cmd](a.consulta, a.k, CACHE, citas)


if __name__ == "__main__":
    main()
