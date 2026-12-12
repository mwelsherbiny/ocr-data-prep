# OCR Dataset Summary

Dataset link: https://huggingface.co/datasets/Mwelsherbiny/ocr-dataset

## What's ready
- 355 student sheets (177 math, 178 text) cleaned, rotated upright, verified, and deduplicated.
- Merged with 682 GNHK pages (1,037 pages total) so the model sees general English handwriting, not just our 40 fixed prompts.
- All images are upright RGB JPEGs capped at 1536px on the longest side.
- Labels cover all handwritten English text and math equations on the page (printed text and Arabic are omitted). Math equation lines have normalized spacing around operators (`w1 * x1`, `sigmoid(z1)`, `dL/dw1`).
- Splits: 798 train / 120 validation / 119 test. No writer or duplicate image appears in more than one split.
- Columns: `image`, `text`, `source` (`student_sheets` or `gnhk`), `domain` (`text` or `math`), `writer_id`, `file_name`.

## Next step
- Fine-tune Qwen-VL (LoRA) on `train`.
- Evaluate CER/WER on `validation` (separately for `text` and `math`) to pick the best checkpoint, then run final eval on `test`.
