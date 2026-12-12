# Handwriting OCR Dataset Prep

Pipeline for extracting, verifying, and packaging handwritten **English text** and **linear math equations** (student sheets + GNHK) for VLM fine-tuning.

**Published Dataset:** [https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset](https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset)

## Pipeline

```mermaid
flowchart TD
    A["raw_drive/ (math/ & paragraph/)"] --> B["1. prep_drive.py\nEXIF upright, trim dark bars, VLM OCR + CER QA"]
    B --> C["2. review_ui.py\nLocal web UI for visual QA & edits"]
    C --> D["3. build_combined_dataset.py\nRGB JPEG 1536px, math spacing, GNHK merge, dedup & writer-disjoint split"]
    D --> E["Hugging Face Dataset\nMwelsherbiny/ocr-dataset (1,037 rows)"]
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
| `text` | `string` | Verbatim handwritten English & math (printed text & Arabic omitted) |
| `source` | `string` | `"student_sheets"` or `"gnhk"` |
| `domain` | `string` | `"text"` or `"math"` |
| `writer_id` | `string` | Writer ID used for strict writer-disjoint splits (`0` overlap) |
| `file_name` | `string` | Unique image ID (`student_<domain>_<writer>_<id>.jpg` or `gnhk_<id>.jpg`) |

## Splits (1,037 Unique Rows, ~410 MB)

| Split | Rows | Share | GNHK Text | Student Text | Student Math |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | 798 | 77.0% | 511 | 144 | 143 |
| `validation` | 120 | 11.6% | 86 | 17 | 17 |
| `test` | 119 | 11.5% | 85 | 17 | 17 |

## Key Design Choices
- **Unified labeling rule**: Every row transcribes all handwritten English text and math equations while ignoring printed form/notebook text and Arabic script.
- **Math normalization**: Operator spacing (`w1 * x1`, `sigmoid(z1)`, `dL/dw1`) is standardized on equation lines (`=`) while preserving English headers and exact student spelling/casing.
- **No leakage**: Exact image duplicates are removed across splits, and writers are strictly disjoint across `train`, `validation`, and `test`.
- **RGB & natural margins**: Images stay RGB (preserves ink vs. ruled lines) with natural paper/desk margins to match real phone photos.
