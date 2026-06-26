> **PROJECT STATUS:** This project is postponed because there is currently no need to process this kind of photo. Many services already do this. I will return to the project if the need arises again.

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

Indexing shows an in-place console progress bar with the number of processed photos, percent complete, number of photos with detections, and the current file.

By default, photos are resized to a maximum side length of `1200` pixels before OCR. For faster indexing, also focus on the lower-body area:

```bash
python3 scripts/detect_bibs.py index ./photos --out ./output --max-side 1200 --roi lower-body
```

`--max-side` controls the working image size before OCR. Increase it for harder photos where the bib is small; decrease it for faster indexing. `--roi lower-body` scans only the lower part of each photo, which is faster when bibs are usually on the runner's lower torso.

You can also lower `--max-candidates` to OCR fewer candidate crops per photo, but setting it too low can miss bibs:

```bash
python3 scripts/detect_bibs.py index ./photos --out ./output --max-side 1200 --roi lower-body --max-candidates 10
```

Search indexed photos by bib number:

```bash
python3 scripts/detect_bibs.py search 123 --index ./output/by_bib.json --photos-dir ./photos
```

`--photos-dir` should be the same source photo directory you used for indexing. It is used to resolve relative paths when copying matches.
If the index only has filenames but the photos are nested in subfolders, search will also look recursively under `--photos-dir` for a matching filename.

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

## TODO

### 1. Use AI for Recognition

Currently, AI does this job better.

### 2. Face Search

The current index format keeps photo paths and detection metadata separate from the recognition method. A later face-search step can add entries such as `faces`, `embedding_model`, and `face_ids` to each photo record without changing the bib lookup output.

### 3. Improve Bib Recognition Speed

Currently, processing is single-threaded. Speed could be improved with parallelization and batching.
