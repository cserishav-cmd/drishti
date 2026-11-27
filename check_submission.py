#!/usr/bin/env python3
"""
DRISHTI 1.0 - submission checker.

Checks your prediction CSV against a test folder, checks your model size,
and prints a MODEL ID that identifies your model file(s).

Usage:
    python check_submission.py yourteam_prediction_test1.csv Demo_Test_1 --model model.pt

Several model files (e.g. a backbone plus a head):
    python check_submission.py pred.csv Demo_Test_1 --model backbone.pt head.pt

It must print READY and a MODEL ID. Run it at home, now, not on challenge day.
Python 3.8+. No third-party packages needed.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Challenge settings
# ---------------------------------------------------------------------------

LABELS = ["sp-01", "sp-02", "sp-03", "sp-04", "sp-05"]

SIZE_LIMIT_MB = 50.0

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

WEIGHT_SUFFIXES = {
    ".pt", ".pth", ".bin", ".ckpt", ".safetensors",
    ".h5", ".keras", ".hdf5", ".pb", ".tflite", ".onnx", ".joblib", ".pkl",
}

# Places libraries quietly drop pretrained weights. These count towards your
# 50 MB if your prediction code loads them.
CACHE_DIRS = [
    "~/.cache/torch/hub/checkpoints",
    "~/.cache/huggingface/hub",
    "~/.keras/models",
    "~/.cache/keras",
    "~/.cache/clip",
    "~/.cache/timm",
]

MB = 1024 * 1024

problems = []
warnings = []


def fail(msg):
    problems.append(msg)


def warn(msg):
    warnings.append(msg)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def check_csv(csv_path, test_dir):
    """Check the prediction file against the test folder. Returns nothing."""
    if not csv_path.is_file():
        fail(f"Prediction file not found: {csv_path}")
        return
    if not test_dir.is_dir():
        fail(f"Test folder not found: {test_dir}")
        return

    expected = {
        p.name for p in test_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    }
    if not expected:
        fail(f"No images found in {test_dir}")
        return

    try:
        with csv_path.open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
    except Exception as exc:
        fail(f"Could not read {csv_path.name}: {exc}")
        return

    rows = [r for r in rows if any(cell.strip() for cell in r)]
    if not rows:
        fail(f"{csv_path.name} is empty")
        return

    header = [c.strip().lower() for c in rows[0]]
    if header[:2] == ["file","predicted"]:
        body = rows[1:]
    else:
        fail(
            "First line must be the header 'filename,label' "
            f"(found: {','.join(rows[0])})"
        )
        body = rows

    seen = {}
    bad_width = 0
    bad_labels = set()

    for i, row in enumerate(body, start=2):
        if len(row) < 2:
            bad_width += 1
            continue
        name = row[0].strip()
        label = row[1].strip()

        if name in seen:
            fail(f"{name} appears more than once (lines {seen[name]} and {i})")
        else:
            seen[name] = i

        if label not in LABELS:
            bad_labels.add(label)

    if bad_width:
        fail(f"{bad_width} line(s) do not have two columns")

    if bad_labels:
        shown = ", ".join(sorted(bad_labels)[:5])
        fail(
            f"Labels not in the allowed set: {shown}. "
            f"Allowed labels are: {', '.join(LABELS)}"
        )

    predicted = set(seen)
    missing = expected - predicted
    extra = predicted - expected

    if missing:
        shown = ", ".join(sorted(missing)[:5])
        more = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
        fail(f"{len(missing)} image(s) have no prediction: {shown}{more}")

    if extra:
        shown = ", ".join(sorted(extra)[:5])
        more = f" (and {len(extra) - 5} more)" if len(extra) > 5 else ""
        fail(f"{len(extra)} row(s) name files not in the test folder: {shown}{more}")

    if not problems:
        print(f"  CSV        : {len(predicted)} rows, one per image. OK")


# ---------------------------------------------------------------------------
# Model size and MODEL ID
# ---------------------------------------------------------------------------

def sha256_of(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_models(model_paths):
    """Size-check the model files and return a MODEL ID, or None on failure."""
    files = []
    for raw in model_paths:
        p = Path(raw).expanduser()
        if not p.exists():
            fail(f"Model file not found: {p}")
            continue
        if p.is_dir():
            inside = sorted(
                q for q in p.rglob("*")
                if q.is_file() and q.suffix.lower() in WEIGHT_SUFFIXES
            )
            if not inside:
                fail(f"No weight files inside the folder {p}")
            files.extend(inside)
        else:
            files.append(p)

    if not files:
        return None

    files = sorted(set(files), key=lambda q: (q.name, str(q)))

    total = 0
    print("  Model      :")
    for p in files:
        size = p.stat().st_size
        total += size
        print(f"               {p.name}  {size / MB:.2f} MB")

    print(f"               total {total / MB:.2f} MB of {SIZE_LIMIT_MB:.0f} MB")

    if total > SIZE_LIMIT_MB * MB:
        over = (total - SIZE_LIMIT_MB * MB) / MB
        fail(
            f"Model is {over:.2f} MB over the {SIZE_LIMIT_MB:.0f} MB limit. "
            "Use a smaller backbone, prune, or save with "
            "include_optimizer=False / state_dict only."
        )
        return None

    digest = hashlib.sha256()
    for p in files:
        digest.update(p.name.encode("utf-8"))
        digest.update(sha256_of(p).encode("ascii"))
    raw = digest.hexdigest()[:10].upper()
    return f"{raw[:4]}-{raw[4:8]}-{raw[8:10]}"


def scan_caches():
    """List pretrained weights sitting in library caches."""
    found = []
    for d in CACHE_DIRS:
        root = Path(d).expanduser()
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES:
                found.append(p)

    if not found:
        return

    found.sort(key=lambda p: -p.stat().st_size)
    print("  Caches     : pretrained weights found on this machine:")
    for p in found[:8]:
        print(f"               {p.stat().st_size / MB:7.2f} MB  {p}")
    if len(found) > 8:
        print(f"               ... and {len(found) - 8} more")
    warn(
        "If your prediction code loads any of the files above, they count "
        "towards your 50 MB. Pass them with --model as well."
    )


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="DRISHTI 1.0 submission checker",
    )
    ap.add_argument("csv", help="your prediction CSV")
    ap.add_argument("test_dir", help="the test image folder, e.g. Demo_Test_1")
    ap.add_argument(
        "--model", nargs="+", required=True,
        help="your model file(s), or a folder of them",
    )
    ap.add_argument(
        "--skip-cache-scan", action="store_true",
        help="do not scan library caches for pretrained weights",
    )
    args = ap.parse_args()

    print()
    print("DRISHTI 1.0 submission check")
    print("-" * 52)

    check_csv(Path(args.csv).expanduser(), Path(args.test_dir).expanduser())
    model_id = check_models(args.model)
    if not args.skip_cache_scan:
        scan_caches()

    print("-" * 52)

    for w in warnings:
        print(f"  NOTE  {w}")

    if problems:
        print()
        print("  NOT READY")
        for p in problems:
            print(f"    - {p}")
        print()
        sys.exit(1)

    print()
    print("  READY")
    print(f"  MODEL ID: {model_id}")
    print()
    print("  Show this screen when you hand in your file.")
    print()
    sys.exit(0)


if __name__ == "__main__":
    main()
