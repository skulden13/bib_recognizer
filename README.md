# Bib Recognizer 🏃‍♂️🔍

Small Python CLI that scans a folder of race photos, detects likely bib numbers with OCR, and writes searchable lists of photos.

<p align="center">
  <img src="./avatar.jpg" alt="Bot Avatar" width="512">
</p>

## Local Development

### Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
```

## Prerequisites

Install Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Install the Tesseract OCR engine:

```bash
brew install tesseract
```

Run tests:

```bash
python3 -m unittest discover
```

## Usage

Index a photo directory:

```bash
python3 scripts/detect_bibs.py index ./photos --out ./output
```

Search indexed photos by bib number:

```bash
python3 scripts/detect_bibs.py search 123 --index ./output/by_bib.json --photos-dir ./photos
```

`--photos-dir` should be the same source photo directory you used for indexing. It is used to resolve relative paths when copying matches.

Copy found photos to the output folder:

```bash
python3 scripts/detect_bibs.py search 123 --index ./output/by_bib.json --photos-dir ./photos --copy
```

Outputs:

- `output/photos.csv`: one row per photo with detected bib candidates.
- `output/photos.json`: same data as JSON.
- `output/by_bib.json`: map of bib number to matching photo paths.
- `output/matches/<bib>/`: copied search results when `--copy` is used.

Useful options:

```bash
python3 scripts/detect_bibs.py index ./photos --min-digits 2 --max-digits 5 --debug-dir ./debug
python3 scripts/detect_bibs.py search 12 --allow-prefix --json
python3 scripts/detect_bibs.py search 123 --copy-to ./selected-photos
```

`--debug-dir` saves candidate crop images so you can inspect what the OCR saw.

The old index command shape still works:

```bash
python3 scripts/detect_bibs.py ./photos --out ./output
```

## Future Face Search

The current index format keeps photo paths and detection metadata separate from the recognition method. A later face-search step can add entries such as `faces`, `embedding_model`, and `face_ids` to each photo record without changing the bib lookup output.
