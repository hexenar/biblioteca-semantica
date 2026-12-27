Español: [README.md](README.md)

# biblioteca-semantica

Local semantic search over a folder of PDFs (built for medical papers).
It extracts the text page by page, splits it into chunks, turns them into vectors with
[EmbeddingGemma 300M](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX)
(ONNX quantized to 4 bits, CPU only) and searches by meaning; results are grouped by document.
It includes a literal search (`grep`) as a baseline to compare against.

Everything runs on your machine. The only network call is the model download, the first time.
The command names and the program's messages are in Spanish.

## What's new · v1.1.0 (2026-12-14)

- **`ambos`** ("both"): a new subcommand that runs the search by meaning and the literal one, and lists first what comes up in both.
- **`aviso` column** ("warning", optional) in the citations CSV: shown with ⚠ next to the result, e.g. to mark a retracted paper.
- **Names with accents** no longer lose their citation when the disk and the CSV store them differently.
- **PDFs with duplicated fonts** (some from Cell Press): their text is now extracted.

To update, just replace `buscar.py`; the index you already built still works. A PDF that was left as
"sin texto" (no text) is not retried on its own: run `touch file.pdf` and then `indexar` again.

## Installation

```bash
python3.12 -m venv ~/.venvs/biblioteca-semantica
~/.venvs/biblioteca-semantica/bin/pip install onnxruntime tokenizers huggingface_hub numpy pypdf
```

The model is **not included**: it is downloaded separately from Hugging Face (~220 MB) on the first
`indexar` or `buscar`. EmbeddingGemma is distributed under the Gemma terms of use
(<https://ai.google.dev/gemma/terms>), not under this code's MIT license.

## Configuration

| Variable | What for | Default |
|---|---|---|
| `BIBLIOTECA_DIR` (or `--biblioteca`) | folder of PDFs to index (that folder only, no subfolders) | none: it is required |
| `BIBLIOTECA_CITAS` (or `--citas`) | optional CSV with columns `archivo` (file) and `cita_vancouver` (citation) to show the citation; an `aviso` column, if present, is shown with ⚠ next to the result (e.g. "RETRACTED, do not cite") | none |
| `BIBLIOTECA_CACHE` | index, text cache and model | `~/.cache/biblioteca-semantica` |

Example:

```bash
export BIBLIOTECA_DIR="$HOME/papers"
export BIBLIOTECA_CITAS="$HOME/papers/index.csv"   # optional
```

## Use

```bash
PY=~/.venvs/biblioteca-semantica/bin/python
$PY buscar.py indexar                 # incremental: only new or changed PDFs; drops deleted ones
$PY buscar.py indexar --limite 20     # try it with the first 20 in alphabetical order
$PY buscar.py buscar "heart failure with mildly reduced ejection fraction" -k 10
$PY buscar.py grep "ejection fraction"   # literal, ignores case and accents
$PY buscar.py ambos "mildly reduced ejection fraction"   # both: what comes up in both goes first
```

- `indexar` saves every 20 PDFs; if you stop it with Ctrl-C, what is done stays and the next run continues.
- Encrypted PDFs or those without a text layer (scans) are left as "sin texto" and listed at the end.
  Those encrypted with AES also need `pip install cryptography` (optional); the ones that could not be
  opened are retried on their own in the next `indexar` run.
- If a PDF is left as "sin texto": scans need OCR before indexing; for a paper that is in PubMed Central,
  the full text there works for checking figures. The search tool does no OCR.
- File names are compared with the CSV in normalized form (NFC), so accents do not break the citation.
- Files with `.bak` in the name are ignored.

Tests (they do not need the model): `$PY -m unittest test_buscar.py`

## License

Code: MIT (see `LICENSE`). Model: Gemma license, downloaded separately.
