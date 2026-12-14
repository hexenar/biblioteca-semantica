# biblioteca-semantica

Buscador semántico local para una carpeta de PDFs (pensado para artículos médicos).
Extrae el texto por página, lo parte en fragmentos, los convierte en vectores con
[EmbeddingGemma 300M](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX)
(ONNX cuantizado a 4 bits, solo CPU) y busca por significado; agrupa los resultados por documento.
Incluye una búsqueda literal (`grep`) como línea base para comparar.

Todo corre en tu máquina. La única llamada de red es la descarga del modelo, la primera vez.

## Novedades · v1.1.0 (14-dic-2026)

- **`ambos`**: nuevo subcomando que corre la búsqueda por significado y la literal y lista primero lo que sale en las dos.
- **Columna `aviso`** (opcional) en el CSV de citas: sale con ⚠ junto al resultado, p. ej. para marcar un artículo retirado.
- **Nombres con acento**: ya no se quedan sin cita cuando el disco y el CSV los guardan de forma distinta.
- **PDF con fuente doble** (algunos de Cell Press): ahora sí se extrae su texto.

Para actualizar basta con reemplazar `buscar.py`; el índice ya creado sigue sirviendo. Un PDF que antes quedó
«sin texto» no se reintenta solo: haz `touch archivo.pdf` y vuelve a correr `indexar`.

*What's new: `ambos` subcommand (semantic + literal together), optional `aviso` warning column, accent-safe file names, PDFs with duplicated font files now readable. Replace `buscar.py`; the existing index still works.*

## Instalación

```bash
python3.12 -m venv ~/.venvs/biblioteca-semantica
~/.venvs/biblioteca-semantica/bin/pip install onnxruntime tokenizers huggingface_hub numpy pypdf
```

El modelo **no viene incluido**: se descarga aparte desde Hugging Face (~220 MB) al primer
`indexar` o `buscar`. EmbeddingGemma se distribuye bajo la licencia de uso de Gemma
(<https://ai.google.dev/gemma/terms>), no bajo la licencia MIT de este código.

## Configuración

| Variable | Para qué | Valor por defecto |
|---|---|---|
| `BIBLIOTECA_DIR` (o `--biblioteca`) | carpeta de PDFs a indexar (solo esa carpeta, sin subcarpetas) | ninguno: es obligatoria |
| `BIBLIOTECA_CITAS` (o `--citas`) | CSV opcional con columnas `archivo` y `cita_vancouver` para mostrar la cita; una columna `aviso`, si existe, sale con ⚠ junto al resultado (p. ej. «RETIRADO, no citar») | ninguno |
| `BIBLIOTECA_CACHE` | índice, caché de texto y modelo | `~/.cache/biblioteca-semantica` |

Ejemplo:

```bash
export BIBLIOTECA_DIR="$HOME/articulos"
export BIBLIOTECA_CITAS="$HOME/articulos/indice.csv"   # opcional
```

## Uso

```bash
PY=~/.venvs/biblioteca-semantica/bin/python
$PY buscar.py indexar                 # incremental: solo PDFs nuevos o cambiados; quita los borrados
$PY buscar.py indexar --limite 20     # prueba con los primeros 20 en orden alfabético
$PY buscar.py buscar "insuficiencia cardiaca con fracción de eyección levemente reducida" -k 10
$PY buscar.py grep "fracción de eyección"   # literal, sin mayúsculas ni acentos
$PY buscar.py ambos "fracción de eyección levemente reducida"   # las dos: primero lo que sale en ambas
```

- `indexar` guarda cada 20 PDFs; si lo cortas con Ctrl-C, lo hecho queda y la siguiente corrida sigue.
- Los PDFs cifrados o sin capa de texto (escaneados) quedan como «sin texto» y se listan al final.
  Los cifrados con AES necesitan además `pip install cryptography` (opcional); los que no se
  pudieron abrir se reintentan solos en la siguiente corrida de `indexar`.
- Si un PDF queda «sin texto»: los escaneados necesitan OCR antes de indexarse; para un artículo que
  está en PubMed Central, el texto completo de PMC sirve para cotejar cifras. El buscador no hace OCR.
- Los nombres de archivo se comparan con el CSV normalizados (NFC), así que los acentos no rompen la cita.
- Se ignoran los archivos con `.bak` en el nombre.

Pruebas (no necesitan el modelo): `$PY -m unittest test_buscar.py`

## Licencia

Código: MIT (ver `LICENSE`). Modelo: licencia Gemma, se descarga aparte.

## In English

Local semantic search over a folder of PDFs (built for medical papers). It extracts text per page,
splits it into overlapping chunks, embeds them with EmbeddingGemma 300M (ONNX, 4-bit, CPU only)
and ranks documents by their best chunk; `grep` gives a literal baseline (case- and accent-insensitive).
Everything runs on your machine; the only network call is the one-time model download (~220 MB).
Set `BIBLIOTECA_DIR` (required) and, optionally, `BIBLIOTECA_CITAS` (CSV with `archivo`,
`cita_vancouver` and an optional `aviso` column shown as a ⚠ warning, e.g. a retracted paper) and `BIBLIOTECA_CACHE`; then run `buscar.py indexar`, `buscar.py buscar "query"`
`buscar.py grep "words"` or `buscar.py ambos "query"` (both; documents found by both come first). Indexing is incremental and resumable. Code: MIT. Model: Gemma terms.
