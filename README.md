# Handwriting OCR Dataset Prep

Pipeline for extracting, verifying, and packaging handwritten **English text** and **linear math equations** (student sheets + GNHK) for VLM fine-tuning.

**Published Dataset:** [https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset](https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset)

## Pipeline

```mermaid
flowchart TD
    A["raw_drive/ (math/ & paragraph/)"] --> B["1. prep_drive.py\nEXIF upright, trim dark bars, VLM OCR + CER QA"]
    B --> C["2. review_ui.py\nLocal web UI for visual QA & edits"]
    C --> D["3. build_combined_dataset.py\nRGB JPEG 1536px, unified LaTeX/math spacing,\nGNHK + HME100K + MathWriting merge, dedup & split"]
    D --> E["Hugging Face Dataset\nMwelsherbiny/ocr-dataset (2,037 rows)"]
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add OPENCODE_API_KEY and HF_TOKEN
```

## Usage

```bash
# 1. Extract & QA student sheets (resumable; use --smoke-test for 5 images)
python prep_drive.py --workers 12

# 2. Visually review, edit labels, or rotate images at http://127.0.0.1:8765
python review_ui.py --port 8765

# 3. Build combined dataset locally (add --push to upload to Hugging Face)
python build_combined_dataset.py --max-dim 1536 --push --hf-repo Mwelsherbiny/ocr-dataset
```

## Dataset Schema

| Column | Type | Description |
| :--- | :--- | :--- |
| `image` | `Image` | Upright RGB JPEG (`quality=95`, max side `1536px`) |
| `text` | `string` | Verbatim handwritten English & raw LaTeX math (printed text & non-English omitted) |
| `source` | `string` | `"student_sheets"`, `"gnhk"`, `"hme100k"`, or `"mathwriting"` |
| `domain` | `string` | `"text"` or `"math"` |
| `writer_id` | `string` | Writer/source ID used for strict disjoint splits (`0` overlap) |
| `file_name` | `string` | Unique image ID (`student_*`, `gnhk_*`, `hme100k_*`, `mathwriting_*`) |

## Splits (2,037 Unique Rows, ~421 MB)

| Split | Rows | Share | GNHK (`text`) | Student (`text`) | Student (`math`) | HME100K (`math`) | MathWriting (`math`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 1,548 | 76.0% | 511 | 144 | 143 | 450 | 300 |
| `validation` | 245 | 12.0% | 86 | 17 | 17 | 75 | 50 |
| `test` | 244 | 12.0% | 85 | 17 | 17 | 75 | 50 |

## Key Design Choices
- **Unified labeling rule**: Text rows transcribe all handwritten English verbatim (ignoring printed text and non-English scripts); math rows use visual-faithful raw LaTeX (stacked fractions → `\frac{a}{b}`, inline slashes → `dL/dw1`).
- **Cohesive math normalization**: Operator and comma spacing (`=`, `+`, `-`, `\times`, `\cdot`, `\geq`, etc.) and LaTeX aliases (`\leq`, `\geq`, `\neq`, `\rightarrow`) are standardized across `student_sheets`, `hme100k`, and `mathwriting`.
- **No leakage**: Exact image duplicates are removed across splits, official benchmark splits are respected, and writers are strictly disjoint across `train`, `validation`, and `test`.
- **RGB & natural margins**: Images stay upright RGB JPEGs (`quality=95`, max `1536px`).
