# OCR Dataset & Fine-Tuning Summary

- Dataset: https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset
- Fine-tuned LoRA adapter: https://huggingface.co/Mwelsherbiny/qwen3-vl-8b-ocr-lora
- Merged 16-bit model: https://huggingface.co/Mwelsherbiny/qwen3-vl-8b-ocr-lora-merged

## Dataset (2,837 unique rows)
- 4 sources merged into upright RGB JPEGs (max 1536px) with strict writer-disjoint splits (0 overlap, 0 duplicate images):
  - `student_sheets`: 355 student notebook sheets (178 English text, 177 inline math).
  - `gnhk`: 682 real-world handwritten English pages.
  - `hme100k`: 600 real camera photos of handwritten 2D math (raw LaTeX).
  - `mathwriting`: 1,200 human-written complex 2D LaTeX expressions (1,100 train / 50 val / 50 test).
- Splits: 2,348 train / 245 validation / 244 test.
- Labels: verbatim handwritten English (printed text & non-English omitted) and visual-faithful raw LaTeX with consistent spacing and aliases (`\leq`, `\geq`, `\neq`, `\rightarrow`).

## Fine-Tuning (`qwen3_vl_ocr_finetune_colab_v4.ipynb`)
- Fine-tuned `Qwen3-VL-8B-Instruct` (4-bit QLoRA, Vision + Language layers, `r=16`, `alpha=16`, `lr=1e-4`, 2 epochs, `repetition_penalty=1.05`).
- Held-out `test` results (`checkpoint-588`, n=244):
  - Overall: **13.23% -> 7.50% CER** (`3.48%` median), **38.25% -> 21.56% WER**
  - `student_sheets / text`: **1.22% CER** (`7.14%` WER)
  - `student_sheets / math`: **3.42% CER** (`20.34%` WER)
  - `hme100k / math`: **7.54% CER** (`0.00%` median, `12.52%` WER)
  - `gnhk / text`: **12.53% CER** (`6.45%` median, `33.59%` WER)
  - `mathwriting / math`: **20.63% CER** (`15.52%` median, `32.18%` WER)

## Next step (Integration)
- Use `Mwelsherbiny/qwen3-vl-8b-ocr-lora` (Unsloth/PEFT) or `Mwelsherbiny/qwen3-vl-8b-ocr-lora-merged` (vLLM / plain transformers).
- Follow Section 12 of `qwen3_vl_ocr_finetune_colab_v4.ipynb` so inference uses the same prompt, `1024*32*32` pixel cap, and `repetition_penalty=1.05`.
