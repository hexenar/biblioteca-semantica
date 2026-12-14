"""Pruebas sin modelo: python -m unittest test_buscar.py"""
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import buscar


def pdf_minimo(paginas):
    """PDF válido con una página por cadena (Helvetica, texto ASCII)."""
    objetos, kids = [], []
    n_pag = len(paginas)
    # 1 catálogo, 2 páginas, 3 fuente, luego (página, contenido) por cada hoja
    for i, texto in enumerate(paginas):
        pag, cont = 4 + 2 * i, 5 + 2 * i
        kids.append(f"{pag} 0 R")
        lineas = [texto[j:j + 80] for j in range(0, len(texto), 80)] if texto else []
        ops = "".join(f"({l.replace('(', '').replace(')', '')}) Tj T* " for l in lineas)
        flujo = f"BT /F1 10 Tf 14 TL 40 760 Td {ops}ET" if ops else ""
        objetos.append((pag, f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                             f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cont} 0 R >>"))
        objetos.append((cont, f"<< /Length {len(flujo)} >>\nstream\n{flujo}\nendstream"))
    objetos = [(1, "<< /Type /Catalog /Pages 2 0 R >>"),
               (2, f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {n_pag} >>"),
               (3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")] + objetos
    salida = b"%PDF-1.4\n"
    offsets = {}
    for num, cuerpo in objetos:
        offsets[num] = len(salida)
        salida += f"{num} 0 obj\n{cuerpo}\nendobj\n".encode("latin-1")
    xref = len(salida)
    salida += f"xref\n0 {len(objetos) + 1}\n0000000000 65535 f \n".encode()
    for num in range(1, len(objetos) + 1):
        salida += f"{offsets[num]:010d} 00000 n \n".encode()
    salida += f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return salida


class ModeloFalso:
    """Vectores deterministas por texto; registra qué se le pidió."""
    def __init__(self):
        self.vistos = []

    def __call__(self, textos):
        self.vistos.extend(textos)
        filas = []
        for t in textos:
            semilla = int(hashlib.sha1(t.encode()).hexdigest()[:8], 16)
            filas.append(np.random.default_rng(semilla).standard_normal(buscar.DIM))
        return buscar.normalizar_l2(np.array(filas, dtype=np.float32))


TEXTO = ("La insuficiencia cardiaca con fraccion de eyeccion levemente reducida se define por FEVI "
         "de 41 a 49 por ciento. ") * 6


class TestFragmentar(unittest.TestCase):
    def test_corto_un_fragmento(self):
        self.assertEqual(buscar.fragmentar("x" * 60), ["x" * 60])

    def test_muy_corto_se_descarta(self):
        self.assertEqual(buscar.fragmentar("12"), [])

    def test_largo_con_traslape_y_sin_partir_palabras(self):
        texto = " ".join(f"palabra{i}" for i in range(600))
        frags = buscar.fragmentar(texto)
        self.assertGreater(len(frags), 3)
        self.assertTrue(all(len(f) <= buscar.TAM_FRAG for f in frags))
        palabras = set(texto.split())
        for f in frags:  # cada fragmento empieza y acaba en palabra completa
            self.assertIn(f.split()[0], palabras)
            self.assertIn(f.split()[-1], palabras)
        for a, b in zip(frags, frags[1:]):  # traslape: el siguiente empieza dentro del anterior
            self.assertIn(b.split()[0], a.split())
        self.assertTrue(frags[-1].endswith("palabra599"))

    def test_limpiar_une_guiones_y_espacios(self):
        self.assertEqual(buscar.limpiar("insufi-\nciencia   cardiaca\n\ncon"), "insuficiencia cardiaca con")


class TestGrep(unittest.TestCase):
    def test_sin_acentos_ni_mayusculas(self):
        texto = "Fracción de EYECCIÓN reducida; la fraccion de eyeccion importa."
        pos = buscar.coincidencias(texto, "fracción de eyección")
        self.assertEqual(len(pos), 2)
        self.assertEqual(pos, [texto.index("Fracción"), texto.index("fraccion")])
        self.assertEqual(len(buscar.coincidencias(texto, "FRACCION   DE eyeccion")), 2)

    def test_ligaduras_mantienen_posicion(self):
        texto = "Una ﬁbrilación auricular"  # «ﬁ» es un solo carácter que se pliega a dos
        pos = buscar.coincidencias(texto, "auricular")
        self.assertEqual(texto[pos[0]:pos[0] + 9], "auricular")
        self.assertEqual(len(buscar.coincidencias(texto, "fibrilacion")), 1)

    def test_sin_coincidencia(self):
        self.assertEqual(buscar.coincidencias("nada aquí", "lipoproteína"), [])


class TestUnaFuente(unittest.TestCase):
    def test_quita_el_fontfile_repetido(self):
        from pypdf.generic import DictionaryObject as D, NameObject as N, NumberObject as I
        desc = D({N("/FontFile"): I(1), N("/FontFile3"): I(2), N("/Flags"): I(4)})
        fuente = D({N("/FontDescriptor"): desc})
        interna = D({N("/FontDescriptor"): D({N("/FontFile"): I(1), N("/FontFile2"): I(2)})})
        forma = D({N("/Resources"): D({N("/Font"): D({N("/F2"): interna})})})
        buscar.una_fuente(D({N("/Font"): D({N("/F1"): fuente}), N("/XObject"): D({N("/X"): forma})}))
        self.assertEqual(sorted(desc), ["/Flags", "/FontFile3"])
        self.assertEqual(list(interna["/FontDescriptor"]), ["/FontFile2"])
        buscar.una_fuente(None)  # página sin recursos


class TestCitas(unittest.TestCase):
    def test_nombre_con_acento_y_aviso(self):
        import contextlib, io, unicodedata
        with tempfile.TemporaryDirectory() as d:
            csv_ = Path(d) / "indice.csv"
            csv_.write_text("archivo,cita_vancouver,aviso\n"
                            + unicodedata.normalize("NFC", "Peña 2026.pdf") + ",Peña J. Rev. 2026.,\"RETIRADO, no citar\"\n"
                            "otro.pdf,Otro A. Rev. 2025.,\n", encoding="utf-8")
            citas = buscar.cargar_citas(csv_)
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            buscar.mostrar(1, "0.900", unicodedata.normalize("NFD", "Peña 2026.pdf"), 3, citas, "texto")
            buscar.mostrar(2, "0.800", "otro.pdf", 1, citas, "texto")
            buscar.mostrar(3, "0.700", "sin-fila.pdf", 1, citas, "texto")
        lineas = salida.getvalue().splitlines()
        self.assertIn("    ⚠ RETIRADO, no citar", lineas)
        self.assertIn("    Peña J. Rev. 2026.", lineas)
        self.assertIn("    Otro A. Rev. 2025.", lineas)
        self.assertEqual(sum("⚠" in l for l in lineas), 1)


class TestCombinar(unittest.TestCase):
    def test_primero_lo_que_sale_en_ambas(self):
        sem = [("a.pdf", 0.9, 1, "ea"), ("b.pdf", 0.8, 2, "eb"), ("c.pdf", 0.7, 3, "ec")]
        lit = [(5, "d.pdf", 4, "ld"), (3, "b.pdf", 9, "lb"), (1, "e.pdf", 1, "le"), (1, "f.pdf", 1, "lf")]
        filas = buscar.combinar(sem, lit, k=2)
        self.assertEqual([(m, a) for m, a, _, _ in filas], [
            ("0.800 + 3 coinc.", "b.pdf"), ("0.900", "a.pdf"), ("0.700", "c.pdf"),
            ("5 coinc.", "d.pdf"), ("1 coinc.", "e.pdf")])
        self.assertEqual(filas[0][2:], (2, "eb"))  # de lo que sale en ambas se muestra el fragmento semántico

    def test_sin_literales(self):
        self.assertEqual(buscar.combinar([("a.pdf", 0.5, 1, "x")], [], 10), [("0.500", "a.pdf", 1, "x")])


class TestAgrupar(unittest.TestCase):
    def test_puntaje_maximo_por_documento(self):
        frags = [{"archivo": "a.pdf", "pagina": 1}, {"archivo": "b.pdf", "pagina": 1},
                 {"archivo": "a.pdf", "pagina": 3}, {"archivo": "c.pdf", "pagina": 2},
                 {"archivo": "b.pdf", "pagina": 5}]
        puntajes = np.array([0.2, 0.5, 0.9, 0.1, 0.4])
        r = buscar.agrupar(puntajes, frags, k=10)
        self.assertEqual([x[0] for x in r], ["a.pdf", "b.pdf", "c.pdf"])
        self.assertAlmostEqual(r[0][1], 0.9)
        self.assertEqual(frags[r[0][2]]["pagina"], 3)  # página del mejor fragmento
        self.assertEqual(len(buscar.agrupar(puntajes, frags, k=2)), 2)


class TestIndexarIncremental(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.bib, self.cache = base / "pdfs", base / "cache"
        self.bib.mkdir()
        (self.bib / "a.pdf").write_bytes(pdf_minimo([TEXTO, "Segunda pagina: " + TEXTO]))
        (self.bib / "b.pdf").write_bytes(pdf_minimo(["Lipoproteina a y riesgo cardiovascular. " * 5]))
        (self.bib / "vacio.pdf").write_bytes(pdf_minimo([""]))
        (self.bib / "roto.pdf").write_bytes(b"esto no es un pdf")
        (self.bib / "viejo.bak.pdf").write_bytes(pdf_minimo([TEXTO]))

    def tearDown(self):
        self.tmp.cleanup()

    def indice(self):
        return buscar.cargar_indice(buscar.rutas(self.cache)[1])

    def test_incremental(self):
        m = ModeloFalso()
        r = buscar.indexar(self.bib, self.cache, m)
        self.assertEqual(r["pdfs"], 4)  # el .bak no entra
        self.assertEqual(r["sin_texto"], ["roto.pdf", "vacio.pdf"])
        docs, frags, vecs = self.indice()
        self.assertEqual(len(frags), vecs.shape[0])
        self.assertEqual({f["archivo"] for f in frags}, {"a.pdf", "b.pdf"})
        self.assertEqual({f["pagina"] for f in frags if f["archivo"] == "a.pdf"}, {1, 2})
        self.assertTrue(all(t.startswith("title: ") for t in m.vistos))

        m2 = ModeloFalso()  # sin cambios: solo reintenta el que no se pudo abrir
        r = buscar.indexar(self.bib, self.cache, m2)
        self.assertEqual((r["procesados"], m2.vistos), (1, []))
        self.assertEqual(r["sin_texto"], ["roto.pdf", "vacio.pdf"])

        (self.bib / "a.pdf").unlink()
        (self.bib / "b.pdf").write_bytes(pdf_minimo(["Texto nuevo sobre estenosis aortica. " * 5]))
        st = (self.bib / "b.pdf").stat()
        os.utime(self.bib / "b.pdf", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        (self.bib / "c.pdf").write_bytes(pdf_minimo(["Fibrilacion auricular y anticoagulacion. " * 5]))
        m3 = ModeloFalso()
        r = buscar.indexar(self.bib, self.cache, m3)
        self.assertEqual((r["procesados"], r["quitados"]), (3, 1))  # b cambiado, c nuevo, roto reintentado
        self.assertTrue(all("estenosis" in t or "Fibrilacion" in t for t in m3.vistos))
        docs, frags, vecs = self.indice()
        self.assertEqual(set(docs), {"b.pdf", "c.pdf", "vacio.pdf", "roto.pdf"})
        self.assertEqual(len(frags), vecs.shape[0])
        self.assertNotIn("a.pdf", {f["archivo"] for f in frags})
        self.assertTrue(all("estenosis" in f["texto"] for f in frags if f["archivo"] == "b.pdf"))
        # la caché de texto de a.pdf y de la versión vieja de b.pdf se limpió; roto.pdf nunca se guarda
        self.assertEqual(len(list((self.cache / "texto").glob("*.json"))), 3)

    def test_limite_procesa_los_primeros_en_orden_alfabetico(self):
        r = buscar.indexar(self.bib, self.cache, ModeloFalso(), limite=2)
        self.assertEqual(set(self.indice()[0]), {"a.pdf", "b.pdf"})
        r = buscar.indexar(self.bib, self.cache, ModeloFalso(), limite=2)  # no borra lo ya indexado
        self.assertEqual((r["pdfs"], r["procesados"]), (2, 0))


if __name__ == "__main__":
    unittest.main()
