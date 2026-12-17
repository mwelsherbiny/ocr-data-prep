# OCR Dataset Summary

Dataset link: https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset

## What's ready
- 2,037 unique handwritten pages/equations across 4 sources (42% text, 58% math):
  - `student_sheets`: 355 student notebook sheets (178 text, 177 linear math), cleaned, upright, verified, and deduplicated.
  - `gnhk`: 682 real-world English handwriting pages.
  - `hme100k`: 600 real camera photos of handwritten 2D math on paper (raw LaTeX).
  - `mathwriting`: 400 human-written complex 2D math expressions in LaTeX (matrices, integrals, Greek symbols, nested fractions).
- All images are upright RGB JPEGs capped at 1536px on the longest side.
- Text labels cover all handwritten English (printed text and non-English omitted). Math labels use visual-faithful raw LaTeX with consistent operator spacing and LaTeX commands (`\leq`, `\geq`, `\neq`, `\rightarrow`) across all math sources.
- Splits: 1,548 train / 245 validation / 244 test. No writer or duplicate image appears in more than one split.
- Columns: `image`, `text`, `source`, `domain`, `writer_id`, `file_name`.

## Next step
- Run zero-shot baseline CER/WER on `validation` (broken down by `source` and `domain`), then fine-tune Qwen-VL (LoRA) on `train`.
- Pick the best checkpoint on `validation`, then run a single final evaluation on `test`.
