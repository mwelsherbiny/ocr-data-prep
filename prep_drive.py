"""Stage and QA handwritten student sheets from raw_drive/ using LiteLLM vision models.

Pipeline per image:
1. Load upright RGB (EXIF-transposed) and trim dark screenshot borders.
2. Transcribe verbatim with primary VLM, auto-rotating if needed.
3. Verify CER against prompts.json (with cross-domain fallback for misplaced folders).
4. Tier 1: auto-accept if CER <= threshold (prose 0.06, math 0.10).
   Tier 2: if CER <= 0.55, run tie-breaker VLM for inter-model consensus (CER <= 0.04).
   Clipped sheets that pass verification are accepted as ACCEPTED_CLIPPED_VERBATIM (train-only).
"""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import threading
import time
import unicodedata

from dotenv import load_dotenv
import litellm
from litellm import completion
import numpy as np
from PIL import Image, ImageFile, ImageOps
import pillow_heif
from pydantic import BaseModel, Field, field_validator
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

load_dotenv()
litellm.suppress_debug_info = True
ImageFile.LOAD_TRUNCATED_IMAGES = True
pillow_heif.register_heif_opener()

# --- Paths & thresholds ---
RAW_DIR = Path("raw_drive")
OUT_DIR = Path("staged_drive")
DROPPED_DIR = OUT_DIR / "dropped"
PROMPTS_PATH = Path("prompts.json")

PRIMARY_MODEL = "opencode_go/deepseek-v4.1-flash"
TIEBREAKER_MODEL = "opencode_go/qwen3.8-flash"

CER_THRESHOLDS = {"prose": 0.06, "math": 0.10}
MAX_CONSENSUS_CER = 0.55
INTER_MODEL_AGREEMENT = 0.04

MAX_VERIFY_RETRIES = 1
MAX_API_RETRIES = 4
API_TIMEOUT = 120
PREVIEW_MAX_DIM = 1536
PREVIEW_JPEG_QUALITY = 85

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tif", ".tiff"}
WRITE_LOCK = threading.Lock()

UNICODE_TRANS = str.maketrans({
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
    "×": "*", "·": "*", "∗": "*", "⋅": "*", "÷": "/", "\u00a0": " ",
})

EXTRACTION_PROMPT = (
    "Analyze this handwritten student sheet for an OCR dataset and return ONLY a single valid JSON object "
    "with these exact keys:\n"
    '{\n'
    '  "rotation_needed": 0 | 90 | 180 | 270,\n'
    '  "block_ids": ["P01", ...],\n'
    '  "verbatim_text": "...",\n'
    '  "has_clipped_edges": true | false,\n'
    '  "notes": "..."\n'
    '}\n\n'
    "Rules:\n"
    "1. rotation_needed: clockwise degrees (0, 90, 180, or 270) needed to make the text upright.\n"
    "2. verbatim_text: transcribe ALL handwritten English text and math equations on the page in natural "
    "top-to-bottom reading order (INCLUDING sample IDs like P01/M01, math section titles like 'Momentum Update', "
    "Team/Student IDs, and section numbers). Keep exact writer spelling mistakes and line breaks; do NOT auto-correct "
    "typos and do NOT convert linear formulas into LaTeX. "
    "OMIT ONLY printed notebook/scanner text (e.g. 'Date:', 'Subject:', 'Scanned with CamScanner') and Arabic/non-English text.\n"
    "3. has_clipped_edges: true if any handwritten word is cut off at the photo border. "
    "If a word is cut off, transcribe ONLY the letters actually visible in the image — do NOT guess or complete cut-off letters.\n"
    "Return ONLY raw JSON, no markdown or commentary."
)


class PageExtraction(BaseModel):
    rotation_needed: int = 0
    block_ids: list[str] = Field(default_factory=list)
    verbatim_text: str
    has_clipped_edges: bool = False
    notes: str = ""

    @field_validator("rotation_needed", mode="before")
    @classmethod
    def coerce_rotation(cls, v):
        m = re.search(r"-?\d+", str(v)) if v is not None else None
        val = int(m.group(0)) % 360 if m else 0
        return val if val in (0, 90, 180, 270) else 0

    @field_validator("block_ids", mode="before")
    @classmethod
    def coerce_block_ids(cls, v):
        if v is None:
            return []
        return [v] if isinstance(v, str) else list(v)


# --- Image & text utilities ---

def extract_writer_id(path: Path) -> str:
    name = path.stem.split(" - ")[-1] if " - " in path.stem else path.stem
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if slug:
        return slug
    # Deterministic fallback for non-ASCII writer names (e.g. Arabic)
    norm_name = unicodedata.normalize("NFC", name.strip().lower())
    return f"writer_{hashlib.sha1(norm_name.encode('utf-8')).hexdigest()[:8]}"


def load_upright_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def trim_dark_bars(img: Image.Image, dark_mean: float = 30.0, dark_std: float = 15.0) -> Image.Image:
    """Deterministically strip black phone screenshot bars without touching the paper."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = gray.shape
    row_bar = (gray.mean(axis=1) < dark_mean) & (gray.std(axis=1) < dark_std)
    col_bar = (gray.mean(axis=0) < dark_mean) & (gray.std(axis=0) < dark_std)

    top = int(np.argmin(row_bar)) if row_bar.any() and not row_bar.all() else 0
    bottom = h - int(np.argmin(row_bar[::-1])) if row_bar.any() and not row_bar.all() else h
    left = int(np.argmin(col_bar)) if col_bar.any() and not col_bar.all() else 0
    right = w - int(np.argmin(col_bar[::-1])) if col_bar.any() and not col_bar.all() else w

    if right - left < 100 or bottom - top < 100:
        return img
    return img.crop((left, top, right, bottom))


def encode_preview_b64(img: Image.Image) -> str:
    preview = img.copy()
    preview.thumbnail((PREVIEW_MAX_DIM, PREVIEW_MAX_DIM), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=PREVIEW_JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def normalize_for_cer(text: str, domain: str) -> str:
    cleaned = text.translate(UNICODE_TRANS).lower()
    if domain == "math":
        return re.sub(r"\s+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def inter_model_cer(text_a: str, text_b: str, domain: str) -> float:
    return round(Levenshtein.normalized_distance(normalize_for_cer(text_a, domain), normalize_for_cer(text_b, domain)), 4)


# --- Vision model & prompt verification ---

def parse_json_response(raw: str | list | None) -> PageExtraction:
    if isinstance(raw, list):
        raw = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw)
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Empty response from vision model")

    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    elif "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]

    try:
        return PageExtraction.model_validate_json(text)
    except Exception:
        return PageExtraction.model_validate(json.loads(text, strict=False))


def call_vision_model(model_id: str, b64_jpeg: str, session_id: str, retry_feedback: str = "") -> PageExtraction:
    prompt = EXTRACTION_PROMPT + (f"\n\nRETRY FEEDBACK FROM VERIFIER:\n{retry_feedback}" if retry_feedback else "")
    last_err = None
    for api_try in range(MAX_API_RETRIES):
        try:
            resp = completion(
                model=model_id,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}", "format": "image/jpeg"}},
                    ],
                }],
                temperature=0.0,
                timeout=API_TIMEOUT,
                reasoning_effort="low",
                litellm_session_id=session_id,
            )
            return parse_json_response(resp.choices[0].message.content)
        except Exception as e:
            last_err = e
            if api_try + 1 < MAX_API_RETRIES:
                is_429 = any(tok in str(e).lower() for tok in ("429", "rate", "too many"))
                delay = min(20.0, (2.0 if is_429 else 1.0) * (2 ** api_try) + random.uniform(0.2, 1.0))
                time.sleep(delay)
    raise last_err


def verify_against_prompts(
    text: str, prompts: dict[str, str], detected_ids: list[str], domain: str
) -> tuple[list[str], float]:
    prefix = "M" if domain == "math" else "P"
    domain_prompts = {k: v for k, v in prompts.items() if k.startswith(prefix)}
    pred_norm = normalize_for_cer(text, domain)
    if not pred_norm:
        return [], 1.0

    norm_prompts = {k: normalize_for_cer(v, domain) for k, v in domain_prompts.items()}
    scored, pos_map = [], {}
    for k, ref_n in norm_prompts.items():
        aln = fuzz.partial_ratio_alignment(ref_n, pred_norm)
        p_score = aln.score if aln else 0.0
        pos_map[k] = aln.dest_start if aln else 0
        score = max(p_score, fuzz.token_set_ratio(ref_n, pred_norm)) if domain == "prose" else p_score
        if score >= 55.0:
            scored.append((k, score))
    scored.sort(key=lambda x: x[1], reverse=True)

    candidates: list[list[str]] = []
    def add(ids: list[str]):
        if ids and ids not in candidates:
            candidates.append(ids)

    # Normalize model-detected header IDs (handles P1 -> P01, MO7 -> M07)
    header_ids = []
    for pid in detected_ids:
        norm = re.sub(r"[^A-Z0-9]", "", str(pid).upper().replace("O", "0"))
        m = re.fullmatch(r"([PM])(\d{1,2})", norm)
        key = f"{m.group(1)}{int(m.group(2)):02d}" if m else norm
        if key in domain_prompts and key not in header_ids:
            header_ids.append(key)
    if header_ids:
        add(header_ids)
        add(sorted(header_ids, key=lambda k: pos_map.get(k, 0)))

    top_keys = [k for k, _ in scored[:5]]
    for k in range(1, len(top_keys) + 1):
        add(sorted(top_keys[:k], key=lambda pid: pos_map[pid]))
        add(sorted(top_keys[:k]))

    best_ids, best_cer = [], 1.0
    for ids in candidates:
        ref_norm = normalize_for_cer("\n\n".join(domain_prompts[k] for k in ids), domain)
        cer = Levenshtein.normalized_distance(pred_norm, ref_norm)
        if cer < best_cer:
            best_ids, best_cer = ids, cer

    return best_ids, round(best_cer, 4)


# --- File discovery & worker ---

def is_valid_image(p: Path) -> bool:
    if not p.is_file() or p.name.startswith("."):
        return False
    if p.suffix.lower() in IMAGE_EXTS:
        return True
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        return False


def collect_images(smoke_test: bool) -> list[Path]:
    all_imgs = sorted(p for p in RAW_DIR.rglob("*") if is_valid_image(p))
    if not smoke_test:
        return all_imgs
    prose = [p for p in all_imgs if "math" not in str(p.parent).lower()]
    math = [p for p in all_imgs if "math" in str(p.parent).lower()]
    return prose[:3] + math[:2]


def process_one(
    idx: int,
    total: int,
    img_path: Path,
    model_id: str,
    tiebreaker_model: str,
    prompts: dict[str, str],
    accepted_path: Path,
    dropped_path: Path,
):
    t0 = time.time()
    rel_path = str(img_path.relative_to(RAW_DIR))
    domain = "math" if "math" in str(img_path.parent).lower() else "prose"
    cer_limit = CER_THRESHOLDS[domain]
    writer_id = extract_writer_id(img_path)
    path_hash = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:6]
    session_id = f"ocr-prep-{domain}-{path_hash}"

    try:
        img = trim_dark_bars(load_upright_rgb(img_path))
    except Exception as e:
        print(f"[{idx}/{total}] SKIPPED_LOAD_FAIL  | {domain} | {rel_path}: {e}", flush=True)
        return None

    b64_jpeg = encode_preview_b64(img)
    feedback = ""
    best = None  # (score_tuple, extraction, matched_ids, cer, domain, img, b64_jpeg)
    rotated_once = False
    attempts_left = MAX_VERIFY_RETRIES + 1
    attempt_num = 0

    while attempts_left > 0:
        attempts_left -= 1
        attempt_num += 1
        try:
            ext = call_vision_model(model_id, b64_jpeg, f"{session_id}-a{attempt_num}", feedback)
        except Exception as e:
            print(f"[{idx}/{total}] API error (pass {attempt_num}) on {rel_path}: {e}", flush=True)
            break

        if ext.rotation_needed and not rotated_once:
            img = trim_dark_bars(img.rotate(-ext.rotation_needed, expand=True))
            b64_jpeg = encode_preview_b64(img)
            rotated_once = True
            feedback = "Image has been rotated upright. Re-transcribe carefully."
            attempts_left = max(attempts_left, 1)
            continue

        ext_text = strip_arabic(ext.verbatim_text)
        cur_domain = domain
        matched_ids, cer = verify_against_prompts(ext_text, prompts, ext.block_ids, cur_domain)
        if not matched_ids:
            other = "prose" if cur_domain == "math" else "math"
            other_ids, other_cer = verify_against_prompts(ext_text, prompts, ext.block_ids, other)
            if other_ids and other_cer <= MAX_CONSENSUS_CER:
                cur_domain, matched_ids, cer = other, other_ids, other_cer

        ext.verbatim_text = ext_text

        score = (not ext.has_clipped_edges, bool(matched_ids), -cer)
        if best is None or score > best[0]:
            best = (score, ext, matched_ids, cer, cur_domain, img, b64_jpeg)

        if not ext.has_clipped_edges and matched_ids and cer <= CER_THRESHOLDS[cur_domain]:
            break
        feedback = (
            f"Previous pass got CER={cer} against prompts {matched_ids}, clipped={ext.has_clipped_edges}. "
            "Confirm you omitted sample IDs/titles/headers, did not skip any visible lines, and re-read carefully."
        )

    if best is None:
        print(f"[{idx}/{total}] SKIPPED_API_FAIL   | {domain} | {rel_path} (will retry next run)", flush=True)
        return None

    _, extraction, matched_ids, cer, domain, img, b64_jpeg = best
    cer_limit = CER_THRESHOLDS[domain]
    consensus_cer, status, drop_reason = None, "DROPPED", ""

    if len(extraction.verbatim_text.strip()) < 10:
        drop_reason = "empty_text"
    elif not matched_ids:
        drop_reason = "no_prompt_match"
    elif cer <= cer_limit:
        status = "ACCEPTED_CLIPPED_VERBATIM" if extraction.has_clipped_edges else "ACCEPTED"
    elif cer <= MAX_CONSENSUS_CER:
        try:
            tie_ext = call_vision_model(tiebreaker_model, b64_jpeg, f"{session_id}-tie")
        except Exception as e:
            print(f"[{idx}/{total}] SKIPPED_TIE_FAIL   | {domain} | {rel_path}: {e}", flush=True)
            return None

        consensus_cer = inter_model_cer(extraction.verbatim_text, tie_ext.verbatim_text, domain)
        is_clipped = extraction.has_clipped_edges or tie_ext.has_clipped_edges
        if consensus_cer <= INTER_MODEL_AGREEMENT:
            status = "ACCEPTED_CLIPPED_VERBATIM" if is_clipped else "ACCEPTED_CONSENSUS"
        else:
            tie_ids, tie_cer = verify_against_prompts(tie_ext.verbatim_text, prompts, tie_ext.block_ids, domain)
            if tie_ids and tie_cer <= cer_limit:
                extraction, matched_ids, cer = tie_ext, tie_ids, tie_cer
                status = "ACCEPTED_CLIPPED_VERBATIM" if is_clipped else "ACCEPTED_TIEBREAKER"
            else:
                drop_reason = f"model_disagreement(cer={consensus_cer})"
    else:
        drop_reason = f"high_cer({cer})"

    out_name = f"drive_{domain}_{writer_id}_{path_hash}.png"
    record = {
        "file_name": out_name,
        "rel_path": rel_path,
        "orig_file": img_path.name,
        "text": extraction.verbatim_text,
        "source": "drive",
        "domain": domain,
        "writer_id": writer_id,
        "matched_ids": matched_ids,
        "cer_vs_prompt": cer,
        "consensus_cer": consensus_cer,
        "clipped": extraction.has_clipped_edges,
        "status": status,
        "drop_reason": drop_reason,
        "notes": extraction.notes,
    }

    target_dir = OUT_DIR / "images" if status.startswith("ACCEPTED") else DROPPED_DIR
    target_jsonl = accepted_path if status.startswith("ACCEPTED") else dropped_path
    img.save(target_dir / out_name, format="PNG", compress_level=1)

    with WRITE_LOCK:
        with target_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"[{idx}/{total}] {status:25} ({time.time() - t0:.1f}s) | {domain:5} | {rel_path} | "
            f"ids={matched_ids} | cer={cer} | agree={consensus_cer} | {drop_reason}",
            flush=True,
        )

    return (status, domain, rel_path, matched_ids, cer, consensus_cer, drop_reason)


def strip_arabic(text: str) -> str:
    """Remove any accidental Arabic script characters while preserving English/math lines."""
    cleaned = re.sub(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]+", "", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(ln for ln in lines if ln)).strip()


def main():
    parser = argparse.ArgumentParser(description="Extract and QA handwritten student sheets into staged_drive/")
    parser.add_argument("--smoke-test", action="store_true", help="Run on 3 prose + 2 math images only")
    parser.add_argument("--model", default=PRIMARY_MODEL, help="Primary LiteLLM vision model")
    parser.add_argument("--tiebreaker-model", default=TIEBREAKER_MODEL, help="Tier 2 consensus vision model")
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker threads (default: 12)")
    args = parser.parse_args()

    if not (os.getenv("OPENCODE_API_KEY") or os.getenv("OPENCODE_GO_API_KEY")):
        raise SystemExit("OPENCODE_API_KEY not found. Add OPENCODE_API_KEY=... to your .env file.")

    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    DROPPED_DIR.mkdir(parents=True, exist_ok=True)

    prompts = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    accepted_path = OUT_DIR / "accepted.jsonl"
    dropped_path = DROPPED_DIR / "dropped.jsonl"

    done_rel: set[str] = set()
    for p in (accepted_path, dropped_path):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if "rel_path" in rec:
                        done_rel.add(rec["rel_path"])

    image_paths = collect_images(args.smoke_test)
    todo = [(i, p) for i, p in enumerate(image_paths, 1) if str(p.relative_to(RAW_DIR)) not in done_rel]
    print(f"Processing {len(todo)}/{len(image_paths)} images with {args.model} (workers={args.workers})...", flush=True)

    t_start = time.time()
    results, failed = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_one, idx, len(image_paths), p, args.model, args.tiebreaker_model, prompts, accepted_path, dropped_path): p
            for idx, p in todo
        }
        for fut in as_completed(futures):
            try:
                res = fut.result()
                if res:
                    results.append(res)
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                print(f"Unexpected error on {futures[fut]}: {e}", flush=True)

    wall = time.time() - t_start
    if results or failed:
        counts = Counter(r[0] for r in results)
        reasons = Counter(r[6] for r in results if r[6])
        print(f"\n--- SUMMARY ({wall:.1f}s, {len(results) / max(wall, 0.1):.2f} img/s) ---")
        print(f"Statuses: {dict(counts)} | skipped_for_retry={failed}")
        if reasons:
            print(f"Drop reasons: {dict(reasons)}")


if __name__ == "__main__":
    main()
