# Test asset for `OcrText.RunTest` (the `--ocr` path)

- `ocr_test_text.png` — same synthetic, known-ground-truth fixture as
  `samples/clients/console/AppConsole.LiteRT/assets/ocr_test_text.png` (copied verbatim, not
  regenerated): two lines of black-on-white text ("Hello LiteRT OCR 2026" / "The quick brown
  fox") rendered with SkiaSharp, used to validate the detection+recognition pipeline
  deterministically end to end.
- The OCR models (`inference.onnx` det + rec pair) are downloaded via
  `dotnet run scripts/download-models.cs -- --model ppocrv6-small-det-onnx,ppocrv6-small-rec-onnx`
  into `externals/models/onnx/PaddlePaddle__PP-OCRv6_small_det_onnx/` and
  `.../PaddlePaddle__PP-OCRv6_small_rec_onnx/` — not committed as binary assets, same
  convention as every other model this repo uses. Both Apache License 2.0, confirmed live on
  Hugging Face 2026-12-23 (`PaddlePaddle/PP-OCRv6_small_det_onnx` /
  `PaddlePaddle/PP-OCRv6_small_rec_onnx`).
- The CTC character vocabulary (18,710 entries) is **not** re-downloaded separately for
  ONNX: this rec model's own `inference.yml` embeds its dictionary inline rather than shipping
  a standalone file, so `OcrText.cs` instead reuses the already-downloaded
  `externals/models/tflite/litert-community__PP-OCRv6-Small-LiteRT/characters.json` from the
  LiteRT runtime's own OCR asset (see that project's `assets/README.md`). This is a deliberate
  cross-runtime reuse, not an oversight — both are conversions of the same
  `PaddlePaddle/PP-OCRv6_small_rec_safetensors` checkpoint, and `OcrText.RunTest` confirms the
  ONNX rec model's actual output class count (18,710) matches that file's length before
  trusting it, rather than assuming the two exports kept the same class ordering.
- Validated end to end: both lines detected and recognized character-for-character correctly
  against `ocr_test_text.png` (scores 0.96/0.93 — same result as the LiteRT variant), and
  smoke-tested (runs without error, 0 false-positive boxes) against a real, cluttered photo
  with only small/angled background text.
