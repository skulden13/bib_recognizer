#!/usr/bin/env python3
"""Detect race bib numbers in photos and create searchable photo lists."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class BibCandidate:
    bib: str
    confidence: float
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class PhotoResult:
    path: str
    bibs: list[str]
    candidates: list[BibCandidate]
    error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan photos, OCR likely bib regions, and create bib-to-photo indexes."
    )

    subparsers = parser.add_subparsers(dest="command")
    add_index_parser(subparsers)
    add_search_parser(subparsers)

    # Backward compatibility for the first iteration's command shape:
    # `detect_bibs.py ./photos --out ./output`.
    known_commands = {"index", "search", "-h", "--help"}
    if len(sys.argv) > 1 and sys.argv[1] not in known_commands:
        sys.argv.insert(1, "index")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        raise SystemExit(2)
    return args


def add_index_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("index", help="Detect bibs in a photo directory.")
    parser.add_argument("photos_dir", type=Path, help="Directory containing photos.")
    parser.add_argument("--out", type=Path, default=Path("output"), help="Output directory.")
    parser.add_argument("--debug-dir", type=Path, help="Optional directory for candidate crop images.")
    parser.add_argument("--min-digits", type=int, default=2, help="Minimum bib length.")
    parser.add_argument("--max-digits", type=int, default=5, help="Maximum bib length.")
    parser.add_argument(
        "--max-side",
        type=int,
        default=1200,
        help="Resize each photo so its longest side is at most this many pixels before OCR.",
    )
    parser.add_argument(
        "--roi",
        choices=("full", "lower-body"),
        default="full",
        help="Region to scan. Use lower-body for faster bib-focused indexing.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=14,
        help="Maximum candidate crops to OCR per photo.",
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scan photos recursively. Enabled by default.",
    )


def add_search_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("search", help="Find photos for a bib number from an index.")
    parser.add_argument("bib", help="Bib number to search for.")
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("output/by_bib.json"),
        help="Path to by_bib.json created by the index command.",
    )
    parser.add_argument(
        "--photos-dir",
        type=Path,
        help="Optional photo root used to print full paths instead of index-relative paths.",
    )
    parser.add_argument("--json", action="store_true", help="Print matching photos as JSON.")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy matching photos to the output folder.",
    )
    parser.add_argument(
        "--copy-to",
        type=Path,
        help="Directory for copied matches. Defaults to <index-dir>/matches/<bib>.",
    )
    parser.add_argument(
        "--allow-prefix",
        action="store_true",
        help="Also return bibs that start with the query, useful for partial bib searches.",
    )


def iter_images(root: Path, recursive: bool) -> Iterable[Path]:
    paths = root.rglob("*") if recursive else root.iterdir()
    for path in sorted(paths):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def load_runtime_dependencies() -> bool:
    global cv2, np, pytesseract, tqdm

    try:
        import cv2
        import numpy as np
        import pytesseract
        from tqdm import tqdm
    except ImportError as exc:
        print(
            f"Missing Python dependency: {exc.name}. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`.",
            file=sys.stderr,
        )
        return False

    return True


def resize_for_detection(image: np.ndarray, max_side: int = 1200) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image, 1.0

    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return resized, scale


def prepare_scan_image(image: np.ndarray, roi: str = "full", max_side: int = 1200) -> np.ndarray:
    if roi == "lower-body":
        height = image.shape[0]
        image = image[int(height * 0.20) :, :]

    if max_side > 0:
        image, _ = resize_for_detection(image, max_side)

    return image


def candidate_regions(image: np.ndarray, prefer_body: bool = False) -> list[tuple[int, int, int, int]]:
    """Find bright rectangular regions that often correspond to race bibs."""
    resized, scale = resize_for_detection(image)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    threshold = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        41,
        5,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 9))
    closed = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = resized.shape[0] * resized.shape[1]
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        area = width * height
        aspect = width / max(height, 1)

        if area < image_area * 0.002 or area > image_area * 0.35:
            continue
        if not 1.2 <= aspect <= 6.5:
            continue
        if width < 45 or height < 18:
            continue

        pad_x = int(width * 0.15)
        pad_y = int(height * 0.30)
        full_x = max(0, int((x - pad_x) / scale))
        full_y = max(0, int((y - pad_y) / scale))
        full_width = min(image.shape[1] - full_x, int((width + 2 * pad_x) / scale))
        full_height = min(image.shape[0] - full_y, int((height + 2 * pad_y) / scale))
        boxes.append((full_x, full_y, full_width, full_height))

    boxes.sort(key=lambda box: box[2] * box[3], reverse=True)
    if prefer_body:
        prioritized_boxes = body_fallback_regions(image) + digit_strip_regions(image) + boxes[:4]
    else:
        prioritized_boxes = digit_strip_regions(image) + boxes[:8] + body_fallback_regions(image)
    return non_max_suppression(prioritized_boxes)[:14]


def digit_strip_regions(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find white digit clusters on darker bib backgrounds."""
    resized, scale = resize_for_detection(image)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    lower_body = gray[int(height * 0.35) :, :]

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lower_body)
    _, threshold = cv2.threshold(clahe, 180, 255, cv2.THRESH_BINARY)
    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
    )
    joined = cv2.dilate(
        threshold,
        cv2.getStructuringElement(cv2.MORPH_RECT, (45, 18)),
        iterations=2,
    )
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = width * height
    boxes: list[tuple[int, int, int, int]] = []
    y_offset = int(height * 0.35)
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        aspect = box_width / max(box_height, 1)
        area = box_width * box_height

        if area < image_area * 0.001 or area > image_area * 0.12:
            continue
        if not 0.7 <= aspect <= 5.5:
            continue
        if box_width < 60 or box_height < 35:
            continue

        pad_x = int(box_width * 0.18)
        pad_y = int(box_height * 0.30)
        full_x = max(0, int((x - pad_x) / scale))
        full_y = max(0, int((y + y_offset - pad_y) / scale))
        full_width = min(image.shape[1] - full_x, int((box_width + 2 * pad_x) / scale))
        full_height = min(image.shape[0] - full_y, int((box_height + 2 * pad_y) / scale))
        boxes.append((full_x, full_y, full_width, full_height))

    return boxes


def body_fallback_regions(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    regions = [
        (0.36, 0.58, 0.14, 0.14),
        (0.43, 0.58, 0.14, 0.14),
        (0.50, 0.58, 0.14, 0.14),
        (0.57, 0.58, 0.14, 0.14),
        (0.36, 0.62, 0.14, 0.14),
        (0.43, 0.62, 0.14, 0.14),
        (0.50, 0.62, 0.14, 0.14),
        (0.57, 0.62, 0.14, 0.14),
        (0.36, 0.66, 0.14, 0.14),
        (0.43, 0.66, 0.14, 0.14),
        (0.50, 0.66, 0.14, 0.14),
        (0.57, 0.66, 0.14, 0.14),
        (0.36, 0.74, 0.14, 0.14),
        (0.43, 0.74, 0.14, 0.14),
        (0.50, 0.74, 0.14, 0.14),
        (0.57, 0.74, 0.14, 0.14),
        (0.36, 0.78, 0.14, 0.14),
        (0.43, 0.78, 0.14, 0.14),
        (0.50, 0.78, 0.14, 0.14),
        (0.57, 0.78, 0.14, 0.14),
        (0.30, 0.38, 0.45, 0.55),
        (0.38, 0.45, 0.30, 0.50),
        (0.18, 0.40, 0.64, 0.52),
    ]
    return [
        (
            int(width * x),
            int(height * y),
            int(width * box_width),
            int(height * box_height),
        )
        for x, y, box_width, box_height in regions
    ]


def non_max_suppression(boxes: list[tuple[int, int, int, int]], overlap_threshold: float = 0.35) -> list[tuple[int, int, int, int]]:
    kept: list[tuple[int, int, int, int]] = []
    for box in boxes:
        if all(intersection_over_union(box, existing) < overlap_threshold for existing in kept):
            kept.append(box)
    return kept


def intersection_over_union(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def preprocess_for_ocr(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 5, 55, 55)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def ocr_variants(crop: np.ndarray) -> list[np.ndarray]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 5, 55, 55)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)

    variants: list[np.ndarray] = []
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.extend([otsu, 255 - otsu])

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        41,
        7,
    )
    variants.append(adaptive)

    for threshold_value in (150, 165, 185):
        _, fixed = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
        variants.append(fixed)

    return variants


def detect_bibs(
    image: np.ndarray,
    min_digits: int,
    max_digits: int,
    debug_dir: Path | None,
    image_stem: str,
    max_side: int = 1200,
    roi: str = "full",
    max_candidates: int = 14,
) -> list[BibCandidate]:
    candidates: list[BibCandidate] = []
    pattern = re.compile(rf"\d{{{min_digits},{max_digits}}}")
    scan_image = prepare_scan_image(image, roi=roi, max_side=max_side)

    regions = candidate_regions(scan_image, prefer_body=roi == "lower-body")
    if max_candidates > 0:
        regions = regions[:max_candidates]

    for index, (x, y, width, height) in enumerate(regions):
        crop = scan_image[y : y + height, x : x + width]
        if crop.size == 0:
            continue

        processed = preprocess_for_ocr(crop)
        if debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_dir / f"{image_stem}-{index:02d}.png"), processed)

        for match, confidence_value in ocr_digit_matches(crop, pattern):
            candidates.append(
                BibCandidate(
                    bib=match,
                    confidence=confidence_value,
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                )
            )

    return dedupe_candidates(candidates)


def ocr_digit_matches(crop: np.ndarray, pattern: re.Pattern[str]) -> list[tuple[str, float]]:
    matches: list[tuple[str, float]] = []
    configs = [
        "--psm 6 -c tessedit_char_whitelist=0123456789",
        "--psm 8 -c tessedit_char_whitelist=0123456789",
        "--psm 13 -c tessedit_char_whitelist=0123456789",
    ]

    for variant in ocr_variants(crop):
        white_ratio = cv2.countNonZero(variant) / variant.size
        if white_ratio < 0.005 or white_ratio > 0.75:
            continue

        for config in configs:
            text = pytesseract.image_to_string(variant, config=config)
            for match in pattern.findall(text):
                matches.append((match, 45.0))

        if 0.02 <= white_ratio <= 0.55:
            component_match = component_digit_candidate(variant)
            if component_match and pattern.fullmatch(component_match):
                matches.append((component_match, 40.0))

    return matches


def component_digit_candidate(binary: np.ndarray) -> str | None:
    mask = (binary > 0).astype("uint8")
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    height, width = binary.shape[:2]
    image_area = height * width
    components: list[tuple[int, int, int, int, int]] = []

    for index in range(1, count):
        x, y, box_width, box_height, area = stats[index]
        if area < image_area * 0.01:
            continue
        if box_height < height * 0.22 or box_width < width * 0.02:
            continue
        if y < height * 0.12 or y + box_height > height * 0.92:
            continue
        if box_height > height * 0.75:
            continue
        components.append((int(x), int(y), int(box_width), int(box_height), int(area)))

    if not 2 <= len(components) <= 5:
        return None

    components.sort()
    digits: list[str] = []
    for x, y, box_width, box_height, _ in components:
        crop = binary[
            max(0, y - 30) : min(height, y + box_height + 30),
            max(0, x - 30) : min(width, x + box_width + 30),
        ]
        crop = cv2.copyMakeBorder(crop, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=0)

        if box_width / max(box_height, 1) < 0.55:
            digits.append("1")
            continue

        readings = [
            pytesseract.image_to_string(
                crop,
                config=f"--psm {psm} -c tessedit_char_whitelist=0123456789",
            ).strip()
            for psm in (8, 10, 13)
        ]
        digit = next((reading for reading in readings if re.fullmatch(r"\d", reading)), None)
        if digit is None:
            return None
        digits.append(digit)

    return "".join(digits)


def dedupe_candidates(candidates: list[BibCandidate]) -> list[BibCandidate]:
    best_by_bib: dict[str, BibCandidate] = {}
    for candidate in candidates:
        existing = best_by_bib.get(candidate.bib)
        if existing is None or candidate.confidence > existing.confidence:
            best_by_bib[candidate.bib] = candidate
    return sorted(best_by_bib.values(), key=lambda item: (-item.confidence, item.bib))


def process_photo(
    path: Path,
    photos_root: Path,
    min_digits: int,
    max_digits: int,
    debug_dir: Path | None,
    max_side: int,
    roi: str,
    max_candidates: int,
) -> PhotoResult:
    image = cv2.imread(str(path))
    relative_path = str(path.relative_to(photos_root))
    if image is None:
        return PhotoResult(path=relative_path, bibs=[], candidates=[], error="Unable to read image")

    try:
        candidates = detect_bibs(
            image,
            min_digits,
            max_digits,
            debug_dir,
            path.stem,
            max_side=max_side,
            roi=roi,
            max_candidates=max_candidates,
        )
    except pytesseract.TesseractNotFoundError:
        raise
    except Exception as exc:  # Keep batch runs moving when one photo is malformed.
        return PhotoResult(path=relative_path, bibs=[], candidates=[], error=str(exc))

    return PhotoResult(
        path=relative_path,
        bibs=[candidate.bib for candidate in candidates],
        candidates=candidates,
    )


def write_outputs(results: list[PhotoResult], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    serializable = [
        {
            "path": result.path,
            "bibs": result.bibs,
            "candidates": [asdict(candidate) for candidate in result.candidates],
            "error": result.error,
        }
        for result in results
    ]

    with (out_dir / "photos.json").open("w", encoding="utf-8") as file:
        json.dump(serializable, file, indent=2)
        file.write("\n")

    by_bib: dict[str, list[str]] = {}
    for result in results:
        for bib in result.bibs:
            by_bib.setdefault(bib, []).append(result.path)

    with (out_dir / "by_bib.json").open("w", encoding="utf-8") as file:
        json.dump(by_bib, file, indent=2, sort_keys=True)
        file.write("\n")

    with (out_dir / "photos.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "bibs", "best_confidence", "error"])
        writer.writeheader()
        for result in results:
            best_confidence = result.candidates[0].confidence if result.candidates else ""
            writer.writerow(
                {
                    "path": result.path,
                    "bibs": " ".join(result.bibs),
                    "best_confidence": best_confidence,
                    "error": result.error or "",
                }
            )


def safe_folder_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "matches"


def copy_matches(
    relative_paths: list[str],
    photos_root: Path | None,
    destination: Path,
) -> tuple[list[str], list[str]]:
    copied: list[str] = []
    missing: list[str] = []
    destination.mkdir(parents=True, exist_ok=True)

    used_destinations: set[Path] = set()
    for relative_path in relative_paths:
        source = resolve_photo_path(relative_path, photos_root)

        
        if source is None:
            missing.append(str(unresolved_photo_path(relative_path, photos_root)))
            continue

        if photos_root:
            target = destination / relative_path
        else:
            target = destination / source.name
        target = unique_destination(target, used_destinations)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(str(target))

    return copied, missing


def display_photo_path(relative_path: str, photos_root: Path | None) -> str:
    resolved = resolve_photo_path(relative_path, photos_root)
    if resolved:
        # print('1 - ' + resolved)
        return str(resolved)
    resolved = str(unresolved_photo_path(relative_path, photos_root))
    # print('2 - ' + resolved)
    return resolved


def unresolved_photo_path(relative_path: str, photos_root: Path | None) -> Path:
    if photos_root:
        return (photos_root / relative_path).resolve()
    return Path(relative_path).expanduser().resolve()


def resolve_photo_path(relative_path: str, photos_root: Path | None) -> Path | None:
    exact_path = unresolved_photo_path(relative_path, photos_root)
    if exact_path.is_file():
        return exact_path

    if photos_root is None or not photos_root.is_dir():
        return None

    relative = Path(relative_path)
    matches = sorted(
        candidate.resolve()
        for candidate in photos_root.rglob(relative.name)
        if candidate.is_file()
    )
    if not matches:
        return None

    relative_parts = relative.parts
    for candidate in matches:
        try:
            candidate_parts = candidate.relative_to(photos_root).parts
        except ValueError:
            continue
        if len(candidate_parts) >= len(relative_parts) and candidate_parts[-len(relative_parts) :] == relative_parts:
            return candidate

    return matches[0]


def unique_destination(path: Path, used_destinations: set[Path]) -> Path:
    if path not in used_destinations and not path.exists():
        used_destinations.add(path)
        return path

    stem = path.stem
    suffix = path.suffix
    for index in range(1, 10_000):
        candidate = path.with_name(f"{stem}-{index}{suffix}")
        if candidate not in used_destinations and not candidate.exists():
            used_destinations.add(candidate)
            return candidate

    raise RuntimeError(f"Unable to find unique destination for {path}")


def run_index(args: argparse.Namespace) -> int:
    photos_dir = args.photos_dir.expanduser().resolve()
    out_dir = args.out.expanduser().resolve()
    debug_dir = args.debug_dir.expanduser().resolve() if args.debug_dir else None

    if not photos_dir.is_dir():
        print(f"Photos directory does not exist: {photos_dir}", file=sys.stderr)
        return 2

    if not load_runtime_dependencies():
        return 2

    if shutil.which("tesseract") is None:
        print(
            "Tesseract OCR engine was not found. Install it with `brew install tesseract`.",
            file=sys.stderr,
        )
        return 2

    image_paths = list(iter_images(photos_dir, args.recursive))
    if not image_paths:
        print(f"No supported images found in {photos_dir}", file=sys.stderr)
        return 1

    results: list[PhotoResult] = []
    found_count = 0
    progress = tqdm(image_paths, desc="Indexing photos", unit="photo")
    for image_path in progress:
        result = process_photo(
            image_path,
            photos_dir,
            args.min_digits,
            args.max_digits,
            debug_dir,
            args.max_side,
            args.roi,
            args.max_candidates,
        )
        results.append(result)
        if result.bibs:
            found_count += 1
        progress.set_postfix(
            found=found_count,
            current=str(image_path.relative_to(photos_dir)),
            refresh=False,
        )

    write_outputs(results, out_dir)
    photos_with_bibs = sum(1 for result in results if result.bibs)
    print(f"Processed {len(results)} photos. Found bib candidates in {photos_with_bibs}.")
    print(f"Wrote {out_dir / 'photos.csv'}")
    print(f"Wrote {out_dir / 'photos.json'}")
    print(f"Wrote {out_dir / 'by_bib.json'}")
    return 0


def run_search(args: argparse.Namespace) -> int:
    index_path = args.index.expanduser().resolve()
    if not index_path.is_file():
        print(
            f"Index not found: {index_path}. Run `python3 scripts/detect_bibs.py index <photos_dir>` first.",
            file=sys.stderr,
        )
        return 2

    with index_path.open("r", encoding="utf-8") as file:
        by_bib = json.load(file)

    matches: dict[str, list[str]]
    if args.allow_prefix:
        matches = {
            bib: paths
            for bib, paths in by_bib.items()
            if str(bib).startswith(args.bib)
        }
    else:
        matches = {args.bib: by_bib.get(args.bib, [])}

    relative_photos = sorted({path for paths in matches.values() for path in paths})
    photos_root = args.photos_dir.expanduser().resolve() if args.photos_dir else None
    photos = [
        display_photo_path(path, photos_root) if photos_root else path
        for path in relative_photos
    ]

    copied: list[str] = []
    missing: list[str] = []
    should_copy = args.copy or args.copy_to is not None
    if should_copy:
        copy_destination = (
            args.copy_to.expanduser().resolve()
            if args.copy_to
            else index_path.parent / "matches" / safe_folder_name(args.bib)
        )
        copied, missing = copy_matches(relative_photos, photos_root, copy_destination)

    if args.json:
        print(
            json.dumps(
                {
                    "query": args.bib,
                    "matches": photos,
                    "copied": copied,
                    "missing": missing,
                },
                indent=2,
            )
        )
    elif photos:
        for photo in photos:
            print(photo)
        if should_copy:
            print(f"Copied {len(copied)} photos.")
            if missing:
                print(f"Skipped {len(missing)} missing photos.", file=sys.stderr)
    else:
        print(f"No photos found for bib {args.bib}.", file=sys.stderr)
        return 1

    return 0


def main() -> int:
    args = parse_args()
    if args.command == "index":
        return run_index(args)
    if args.command == "search":
        return run_search(args)

    print(f"Unknown command: {args.command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
