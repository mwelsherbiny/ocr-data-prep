# Handwriting OCR Dataset Prep & Qwen3-VL Fine-Tuning

End-to-end pipeline for preparing a 4-source handwritten **English text** and **math (inline + 2D LaTeX)** dataset and fine-tuning **Qwen3-VL-8B-Instruct** with 4-bit QLoRA.

- **Dataset:** [https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset](https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset)
- **Fine-Tuned LoRA Adapter:** [https://huggingface.co/Mwelsherbiny/qwen3-vl-8b-ocr-lora](https://huggingface.co/Mwelsherbiny/qwen3-vl-8b-ocr-lora)
- **Merged 16-bit Model:** [https://huggingface.co/Mwelsherbiny/qwen3-vl-8b-ocr-lora-merged](https://huggingface.co/Mwelsherbiny/qwen3-vl-8b-ocr-lora-merged)

## Pipeline

```mermaid
flowchart TD
    A["raw_drive/ (math/ & paragraph/)"] --> B["1. prep_drive.py\nEXIF upright, trim dark bars, VLM OCR + CER QA"]
    B --> C["2. review_ui.py\nLocal web UI for visual QA & edits"]
    C --> D["3. build_combined_dataset.py\nRGB JPEG 1536px, unified LaTeX/math spacing,\nGNHK + HME100K + MathWriting merge, dedup & split"]
    D --> E["Hugging Face Dataset\nMwelsherbiny/ocr-dataset (2,837 rows)"]
    E --> F["4. qwen3_vl_ocr_finetune_colab_v4.ipynb\n4-bit QLoRA (Vision + LLM), batched eval & HF push"]
    F --> G["Hugging Face Models\nqwen3-vl-8b-ocr-lora & -merged"]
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

## Splits (2,837 Unique Rows, ~427 MB)

| Split | Rows | Share | GNHK (`text`) | Student (`text`) | Student (`math`) | HME100K (`math`) | MathWriting (`math`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 2,348 | 82.8% | 511 | 144 | 143 | 450 | 1,100 |
| `validation` | 245 | 8.6% | 86 | 17 | 17 | 75 | 50 |
| `test` | 244 | 8.6% | 85 | 17 | 17 | 75 | 50 |

## Fine-Tuning Results (v4 `checkpoint-588` on Held-Out `test`, n=244)

| Slice | Count | Zero-Shot CER | Fine-Tuned CER | Median CER | Zero-Shot WER | Fine-Tuned WER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `student_sheets / text` | 17 | 2.75% | **1.22%** | 1.11% | 23.39% | **7.14%** |
| `student_sheets / math` | 17 | 15.84% | **3.42%** | 2.92% | 38.15% | **20.34%** |
| `gnhk / text` | 85 | 17.99% | **12.53%** | 6.45% | 46.64% | **33.59%** |
| `hme100k / math` | 75 | 27.22% | **7.54%** | **0.00%** | 48.73% | **12.52%** |
| `mathwriting / math` | 50 | 40.30% | **20.63%** | 15.52% | 67.82% | **32.18%** |
| **OVERALL** | **244** | **13.23%** | **7.50%** | **3.48%** | **38.25%** | **21.56%** |

## Notebooks
- `qwen3_vl_ocr_finetune_colab_v4.ipynb` — Final run (2,837-row dataset, Vision+LLM LoRA, `repetition_penalty=1.05`, batched eval, full val & test Before/After charts + deployment snippet).
- `qwen3_vl_ocr_finetune_colab_v3.ipynb` — Earlier run on 2,037 rows (`8.28%` test CER).
- `qwen3_vl_ocr_finetune_colab_v2.ipynb` — Initial 2-source baseline run (`student_sheets` + `gnhk`).

## Key Design Choices
- **Unified labeling rule**: Text rows transcribe all handwritten English verbatim (ignoring printed text and non-English scripts); math rows use visual-faithful raw LaTeX (stacked fractions → `\frac{a}{b}`, inline slashes → `dL/dw1`).
- **Cohesive math normalization**: Operator and comma spacing (`=`, `+`, `-`, `\times`, `\cdot`, `\geq`, etc.) and LaTeX aliases (`\leq`, `\geq`, `\neq`, `\rightarrow`) are standardized across `student_sheets`, `hme100k`, and `mathwriting`.
- **No leakage**: Exact image duplicates are removed across splits, official benchmark splits are respected, and writers are strictly disjoint across `train`, `validation`, and `test`.
- **RGB & natural margins**: Images stay upright RGB JPEGs (`quality=95`, max `1536px`).
