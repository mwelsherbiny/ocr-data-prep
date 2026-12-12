"""Build and optionally push the combined Drive + GNHK handwriting OCR dataset.

- Standardizes all images to upright RGB JPEG (quality=95, subsampling=0, longest side <= --max-dim).
- Canonicalizes linear math operator spacing on equation lines while preserving English headers and exact spelling/casing.
- Enforces strict writer-disjoint train / validation / test splits (clipped sheets pinned to train only).
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re

from datasets import Dataset, DatasetDict, Features, Image as HFImage, Value, load_dataset
from dotenv import load_dotenv
from PIL import Image, ImageFile, ImageOps

load_dotenv()
ImageFile.LOAD_TRUNCATED_IMAGES = True

STAGED_DIR = Path("staged_drive")
ACCEPTED_JSONL = STAGED_DIR / "accepted.jsonl"
IMAGES_DIR = STAGED_DIR / "images"

GNHK_REPO = "radhakrishnadeshpande/gnhk-pagelevel"
DEFAULT_HF_REPO = "Mwelsherbiny/ocr-dataset"
DEFAULT_OUT_DIR = Path("combined_dataset")

UNICODE_CLEAN = str.maketrans({
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
    "×": "*", "·": "*", "∗": "*", "⋅": "*", "÷": "/", "\u00a0": " ",
})


def normalize_prose(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.translate(UNICODE_CLEAN).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip())


def normalize_math(text: str) -> str:
    """Normalize operator spacing on equation lines (=) while preserving English headers/titles."""
    out = []
    for raw in text.translate(UNICODE_CLEAN).splitlines():
        s = re.sub(r"[ \t]+", " ", raw).strip()
        if not s:
            if out and out[-1] != "":
                out.append("")
            continue
        if "=" in s:
            s = re.sub(r"\s*/\s*", "/", s)                     # dL/dw1
            s = re.sub(r"\s*([=+\-*><])\s*", r" \1 ", s)       # w1 * x1 + b1
            s = re.sub(r"([A-Za-z0-9_])\s+\(", r"\1(", s)      # sigmoid(z1)
            s = re.sub(r"\(\s+", "(", s)
            s = re.sub(r"\s+\)", ")", s)
            s = re.sub(r"\s*,\s*", ", ", s)
            s = re.sub(r"[ \t]+", " ", s).strip()
        out.append(s)
    return "\n".join(out).strip()


def to_standard_jpeg(img: Image.Image, max_dim: int, quality: int = 95) -> bytes:
    im = ImageOps.exif_transpose(img).convert("RGB")
    if max(im.size) > max_dim:
        im = im.copy()
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
    return buf.getvalue()


def load_drive_rows(max_dim: int) -> list[dict]:
    rows = []
    for line in ACCEPTED_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        with Image.open(IMAGES_DIR / r["file_name"]) as im:
            jpg_bytes = to_standard_jpeg(im, max_dim=max_dim)

        raw_domain = r["domain"]
        domain = "math" if raw_domain == "math" else "text"
        suffix = Path(r["file_name"]).stem.split("_")[-1]
        jpg_name = f"student_{domain}_{r['writer_id']}_{suffix}.jpg"
        rows.append({
            "image": {"bytes": jpg_bytes, "path": jpg_name},
            "text": normalize_math(r["text"]) if domain == "math" else normalize_prose(r["text"]),
            "source": "student_sheets",
            "domain": domain,
            "writer_id": f"student_{r['writer_id']}",
            "file_name": jpg_name,
            "_pin_train": r.get("status") == "ACCEPTED_CLIPPED_VERBATIM",
        })
    return rows


def load_gnhk_rows(split: str, max_dim: int) -> list[dict]:
    rows = []
    for idx, item in enumerate(load_dataset(GNHK_REPO, split=split)):
        text = normalize_prose(item.get("text") or "")
        if not text:
            continue
        stem = Path(item.get("filename") or f"{split}_{idx:04d}.jpg").stem
        jpg_name = f"gnhk_{stem}.jpg"
        rows.append({
            "image": {"bytes": to_standard_jpeg(item["image"], max_dim=max_dim), "path": jpg_name},
            "text": text,
            "source": "gnhk",
            "domain": "text",
            "writer_id": f"gnhk_{re.sub(r'[^a-z0-9]+', '_', stem.lower()).strip('_')}",
            "file_name": jpg_name,
            "_pin_train": False,
        })
    return rows


def split_by_writer(
    rows: list[dict], val_ratio: float, test_ratio: float, seed: int
) -> tuple[list[dict], list[dict], list[dict]]:
    by_writer: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_writer[r["writer_id"]].append(r)

    # Pin clipped_verbatim writers to train so validation & test stay 100% clean
    pinned = [w for w, wrows in sorted(by_writer.items()) if any(x.get("_pin_train") for x in wrows)]
    eligible = [w for w in sorted(by_writer.keys()) if w not in set(pinned)]

    random.Random(seed).shuffle(eligible)
    n_val = round(len(by_writer) * val_ratio)
    n_test = round(len(by_writer) * test_ratio)

    val_w = set(eligible[:n_val])
    test_w = set(eligible[n_val : n_val + n_test])
    train_w = set(pinned) | set(eligible[n_val + n_test :])
    assert not (train_w & val_w) and not (train_w & test_w) and not (val_w & test_w)

    return (
        [r for r in rows if r["writer_id"] in train_w],
        [r for r in rows if r["writer_id"] in val_w],
        [r for r in rows if r["writer_id"] in test_w],
    )


def deduplicate_splits(splits: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Remove exact duplicate images (by JPEG MD5) across train/validation/test."""
    seen: set[str] = set()
    out: dict[str, list[dict]] = {}
    removed = 0
    for name in ("train", "validation", "test"):
        kept = []
        for r in splits[name]:
            h = hashlib.md5(r["image"]["bytes"]).hexdigest()
            if h in seen:
                removed += 1
                continue
            seen.add(h)
            kept.append(r)
        out[name] = kept
    if removed:
        print(f"Removed {removed} exact duplicate images across splits.")
    return out
def main():
    parser = argparse.ArgumentParser(description="Build and push the combined Drive + GNHK OCR dataset")
    parser.add_argument("--max-dim", type=int, default=1536, help="Max longest image side in px (default: 1536)")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Drive validation writer ratio (default: 0.10)")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="Drive test writer ratio (default: 0.10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Local dataset output directory")
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Target Hugging Face dataset repo ID")
    parser.add_argument("--push", action="store_true", help="Push built dataset to Hugging Face Hub")
    parser.add_argument("--private", action="store_true", help="Push Hugging Face repo as private")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    print(f"Building combined dataset (max_dim={args.max_dim})...")
    drive_tr, drive_va, drive_te = split_by_writer(load_drive_rows(args.max_dim), args.val_ratio, args.test_ratio, args.seed)
    gnhk_tr = load_gnhk_rows("train", args.max_dim)
    _, gnhk_va, gnhk_te = split_by_writer(load_gnhk_rows("test", args.max_dim), 0.5, 0.5, args.seed)

    splits = deduplicate_splits({
        "train": drive_tr + gnhk_tr,
        "validation": drive_va + gnhk_va,
        "test": drive_te + gnhk_te,
    })

    # Verify strict writer-disjointness across all splits
    w_sets = {k: {r["writer_id"] for r in v} for k, v in splits.items()}
    assert not (w_sets["train"] & w_sets["validation"])
    assert not (w_sets["train"] & w_sets["test"])
    assert not (w_sets["validation"] & w_sets["test"])

    rng = random.Random(args.seed)
    for rows in splits.values():
        rng.shuffle(rows)

    features = Features({
        "image": HFImage(),
        "text": Value("string"),
        "source": Value("string"),
        "domain": Value("string"),
        "writer_id": Value("string"),
        "file_name": Value("string"),
    })
    clean_splits = {
        k: [{col: r[col] for col in features} for r in v]
        for k, v in splits.items()
    }
    ds_dict = DatasetDict({k: Dataset.from_list(v, features=features) for k, v in clean_splits.items()})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(args.out_dir))

    total = sum(len(v) for v in splits.values())
    print("\n=== COMBINED DATASET SUMMARY ===")
    for name, rows in splits.items():
        mb = sum(len(r["image"]["bytes"]) for r in rows) / (1024 * 1024)
        mix = dict(Counter((r["source"], r["domain"]) for r in rows))
        print(f"  {name:10}: {len(rows):4d} ({len(rows)/total*100:4.1f}%) | {mb:5.1f} MB | writers={len(w_sets[name]):3d} | {mix}")
    print(f"Writer overlap: 0 | Saved to: {args.out_dir.resolve()}")

    if args.push:
        ds_dict.push_to_hub(args.hf_repo, private=args.private, token=token)
        print(f"Pushed -> https://huggingface.co/datasets/{args.hf_repo}")


if __name__ == "__main__":
    main()
