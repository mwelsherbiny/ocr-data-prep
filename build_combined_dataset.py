"""Build and optionally push the combined handwriting OCR dataset.

Sources merged:
- student_sheets: Verified student notebook photos (English text + linear math).
- gnhk: Real-world handwritten English pages (radhakrishnadeshpande/gnhk-pagelevel).
- hme100k: Real camera photos of handwritten 2D math equations on paper (ConstantHao/HME100K).
- mathwriting: Human-written complex 2D math expressions in LaTeX (deepcopy/MathWriting-human).

Standards enforced:
- Upright RGB JPEGs (quality=95, subsampling=0, longest side <= --max-dim).
- Clean raw LaTeX on 2D math; canonical operator spacing on linear math equation lines.
- Strict writer-disjoint & source-split-respecting train / validation / test splits.
- Exact image MD5 deduplication across all splits.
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
HME100K_REPO = "ConstantHao/HME100K"
MATHWRITING_REPO = "deepcopy/MathWriting-human"
DEFAULT_HF_REPO = "Mwelsherbiny/ocr-dataset"
DEFAULT_OUT_DIR = Path("combined_dataset")

UNICODE_CLEAN = str.maketrans({
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-",
    "\u00d7": "*", "\u00b7": "*", "\u2217": "*", "\u22c5": "*", "\u00f7": "/", "\u00a0": " ",
})

LATEX_ALIAS_MAP = {
    r"\le": r"\leq",
    r"\ge": r"\geq",
    r"\ne": r"\neq",
    r"\to": r"\rightarrow",
}
LATEX_BIN_OPS = {
    "=", "+", "-", "<", ">", r"\times", r"\cdot", r"\div", r"\pm", r"\mp",
    r"\leq", r"\geq", r"\neq", r"\approx", r"\equiv",
    r"\rightarrow", r"\Rightarrow", r"\leftrightarrow", r"\in", r"\subset",
}
LATEX_UNARY_PREV = {"(", "[", "{", "=", ",", ";", ":", "+", "-", "<", ">", r"\\", "&", "^", "_"}
LATEX_TOKEN_RE = re.compile(r"\\(?:begin|end)\{[A-Za-z*]+\}|\\\\|\\[A-Za-z]+|\\[^A-Za-z\s]|[A-Za-z0-9]|\S")
HME_SKIP_TOKENS = (r"\uparrow", r"\downarrow", r"\textcircled", r"\square", r"\boxed")


def normalize_prose(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.translate(UNICODE_CLEAN).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip())


def normalize_linear_math(text: str) -> str:
    """Normalize operator spacing on linear equation lines (=) while preserving English headers."""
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


def normalize_latex(raw: str) -> str:
    """Normalize LaTeX from both HME100K (space-tokenized) and MathWriting (compact) into one cohesive style."""
    # Preserve \begin{...} / \end{...} environment names intact by tokenizing commands + symbols cleanly
    tokens = [LATEX_ALIAS_MAP.get(tok, tok) for tok in LATEX_TOKEN_RE.findall(raw.strip())]
    if not tokens:
        return ""
    out = [tokens[0]]
    for i in range(1, len(tokens)):
        prev, curr = tokens[i - 1], tokens[i]
        prev_is_begin = prev.startswith(r"\begin{")
        prev_is_unary = prev in ("+", "-") and (
            i == 1 or tokens[i - 2] in LATEX_UNARY_PREV or tokens[i - 2].startswith(r"\begin{")
        )
        curr_is_unary = curr in ("+", "-") and (prev in LATEX_UNARY_PREV or prev_is_begin)

        need_space = False
        if re.fullmatch(r"\\[A-Za-z]+", prev) and re.match(r"^[A-Za-z]", curr):
            need_space = True
        elif prev in LATEX_BIN_OPS and not prev_is_unary:
            need_space = True
        elif curr in LATEX_BIN_OPS and not curr_is_unary:
            need_space = True
        elif prev in (",", ";", r"\\", "&") or curr in ("&", r"\\"):
            need_space = True

        out.append((" " if need_space else "") + curr)
    return "".join(out).strip()


def to_standard_jpeg(img: Image.Image, max_dim: int, quality: int = 95) -> bytes:
    im = ImageOps.exif_transpose(img).convert("RGB")
    if max(im.size) > max_dim:
        im = im.copy()
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
    return buf.getvalue()


def load_student_rows(max_dim: int) -> list[dict]:
    rows = []
    for line in ACCEPTED_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        with Image.open(IMAGES_DIR / r["file_name"]) as im:
            jpg_bytes = to_standard_jpeg(im, max_dim=max_dim)

        domain = "math" if r["domain"] == "math" else "text"
        suffix = Path(r["file_name"]).stem.split("_")[-1]
        jpg_name = f"student_{domain}_{r['writer_id']}_{suffix}.jpg"
        rows.append({
            "image": {"bytes": jpg_bytes, "path": jpg_name},
            "text": normalize_linear_math(r["text"]) if domain == "math" else normalize_prose(r["text"]),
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


def load_hme100k_subset(split: str, count: int, max_dim: int, seed: int, token: str | None) -> list[dict]:
    """Stream a crisp, pure-math, difficulty-diverse subset from ConstantHao/HME100K."""
    if count <= 0:
        return []
    # Stream a 3x pool so we can stratify across short/medium/long LaTeX expressions
    pool_target = count * 3
    ds = load_dataset(HME100K_REPO, split=split, streaming=True, token=token)
    pool = []
    for idx, item in enumerate(ds):
        raw_label = (item.get("label") or "").strip()
        if not raw_label or any(bad in raw_label for bad in HME_SKIP_TOKENS):
            continue
        img = item["image"]
        w, h = img.size
        if h < 45 or w < 80:
            continue
        latex = normalize_latex(raw_label)
        if len(latex) < 6:
            continue
        pool.append((len(latex), idx, item.get("image_path") or f"{split}_{idx}.jpg", img, latex))
        if len(pool) >= pool_target:
            break

    # Stratified sample across 3 complexity buckets (short / medium / long LaTeX)
    pool.sort(key=lambda x: x[0])
    third = len(pool) // 3
    buckets = [pool[:third], pool[third : 2 * third], pool[2 * third :]]
    rng = random.Random(seed)
    chosen = []
    per_bucket = [count // 3, count // 3, count - 2 * (count // 3)]
    for b, k in zip(buckets, per_bucket):
        rng.shuffle(b)
        chosen.extend(b[:k])

    rows = []
    for _, idx, img_path, img, latex in chosen:
        stem = Path(img_path.replace("\\", "/")).stem
        jpg_name = f"hme100k_{stem}.jpg"
        rows.append({
            "image": {"bytes": to_standard_jpeg(img, max_dim=max_dim), "path": jpg_name},
            "text": latex,
            "source": "hme100k",
            "domain": "math",
            "writer_id": f"hme100k_{stem.lower()}",
            "file_name": jpg_name,
            "_pin_train": False,
        })
    return rows


def load_mathwriting_subset(split: str, count: int, max_dim: int, seed: int, token: str | None) -> list[dict]:
    """Stream a complexity-diverse human-written LaTeX subset from deepcopy/MathWriting-human."""
    if count <= 0:
        return []
    pool_target = count * 3
    ds = load_dataset(MATHWRITING_REPO, split=split, streaming=True, token=token)
    pool = []
    for idx, item in enumerate(ds):
        latex = normalize_latex(item.get("latex") or "")
        if len(latex) < 8:
            continue
        img = item["image"]
        w, h = img.size
        if h < 45 or w < 80:
            continue
        pool.append((len(latex), idx, img, latex))
        if len(pool) >= pool_target:
            break

    pool.sort(key=lambda x: x[0])
    third = len(pool) // 3
    buckets = [pool[:third], pool[third : 2 * third], pool[2 * third :]]
    rng = random.Random(seed)
    chosen = []
    per_bucket = [count // 3, count // 3, count - 2 * (count // 3)]
    for b, k in zip(buckets, per_bucket):
        rng.shuffle(b)
        chosen.extend(b[:k])

    rows = []
    for _, idx, img, latex in chosen:
        jpg_name = f"mathwriting_{split}_{idx:05d}.jpg"
        rows.append({
            "image": {"bytes": to_standard_jpeg(img, max_dim=max_dim), "path": jpg_name},
            "text": latex,
            "source": "mathwriting",
            "domain": "math",
            "writer_id": f"mathwriting_{split}_{idx:05d}",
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
    parser = argparse.ArgumentParser(description="Build and push the combined handwriting OCR dataset")
    parser.add_argument("--max-dim", type=int, default=1536, help="Max longest image side in px (default: 1536)")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Student sheets val writer ratio (default: 0.10)")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="Student sheets test writer ratio (default: 0.10)")
    parser.add_argument("--hme100k-train", type=int, default=450, help="HME100K train samples (default: 450)")
    parser.add_argument("--hme100k-eval", type=int, default=150, help="HME100K val+test samples split 50/50 (default: 150)")
    parser.add_argument("--mathwriting-train", type=int, default=1100, help="MathWriting train samples (default: 1100)")
    parser.add_argument("--mathwriting-val", type=int, default=50, help="MathWriting val samples (default: 50)")
    parser.add_argument("--mathwriting-test", type=int, default=50, help="MathWriting test samples (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Local dataset output directory")
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Target Hugging Face dataset repo ID")
    parser.add_argument("--push", action="store_true", help="Push built dataset to Hugging Face Hub")
    parser.add_argument("--private", action="store_true", help="Push Hugging Face repo as private")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

    print(f"1/4 Loading student_sheets (max_dim={args.max_dim})...", flush=True)
    stu_tr, stu_va, stu_te = split_by_writer(load_student_rows(args.max_dim), args.val_ratio, args.test_ratio, args.seed)

    print("2/4 Loading GNHK...", flush=True)
    gnhk_tr = load_gnhk_rows("train", args.max_dim)
    _, gnhk_va, gnhk_te = split_by_writer(load_gnhk_rows("test", args.max_dim), 0.5, 0.5, args.seed)

    print(f"3/4 Streaming HME100K ({args.hme100k_train} train, {args.hme100k_eval} eval)...", flush=True)
    hme_tr = load_hme100k_subset("train", args.hme100k_train, args.max_dim, args.seed, token)
    hme_eval = load_hme100k_subset("test", args.hme100k_eval, args.max_dim, args.seed, token)
    _, hme_va, hme_te = split_by_writer(hme_eval, 0.5, 0.5, args.seed)

    print(
        f"4/4 Streaming MathWriting ({args.mathwriting_train} train, "
        f"{args.mathwriting_val} val, {args.mathwriting_test} test)...",
        flush=True,
    )
    mw_tr = load_mathwriting_subset("train", args.mathwriting_train, args.max_dim, args.seed, token)
    mw_va = load_mathwriting_subset("val", args.mathwriting_val, args.max_dim, args.seed, token)
    mw_te = load_mathwriting_subset("test", args.mathwriting_test, args.max_dim, args.seed, token)

    splits = deduplicate_splits({
        "train": stu_tr + gnhk_tr + hme_tr + mw_tr,
        "validation": stu_va + gnhk_va + hme_va + mw_va,
        "test": stu_te + gnhk_te + hme_te + mw_te,
    })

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
    clean_splits = {k: [{col: r[col] for col in features} for r in v] for k, v in splits.items()}
    ds_dict = DatasetDict({k: Dataset.from_list(v, features=features) for k, v in clean_splits.items()})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(args.out_dir))

    total = sum(len(v) for v in splits.values())
    print("\n=== COMBINED DATASET SUMMARY ===")
    for name, rows in splits.items():
        mb = sum(len(r["image"]["bytes"]) for r in rows) / (1024 * 1024)
        by_src = dict(Counter(r["source"] for r in rows))
        by_dom = dict(Counter(r["domain"] for r in rows))
        print(f"  {name:10}: {len(rows):4d} ({len(rows)/total*100:4.1f}%) | {mb:5.1f} MB | dom={by_dom} | src={by_src}")
    print(f"Total: {total} unique rows | Writer overlap: 0 | Saved to: {args.out_dir.resolve()}")

    if args.push:
        ds_dict.push_to_hub(args.hf_repo, private=args.private, token=token)
        print(f"Pushed -> https://huggingface.co/datasets/{args.hf_repo}")


if __name__ == "__main__":
    main()
