# Test assets for `RunTensorInferenceTest`

- `Welsh_Springer_Spaniel.jpg`, `imagenet_labels.txt` — copied unmodified from
  `externals/native/LiteRT-main/LiteRT-main/litert/js/demos/mobilenetv2/static/`,
  Google's own official LiteRT.js MobileNetV2 demo fixtures (Apache License 2.0,
  already vendored in this repo as part of the LiteRT-main source checkout).
  `imagenet_labels.txt` is the standard 1000-class ImageNet-1k label list, one
  label per line, 0-indexed, no "background" class — directly aligned with this
  model's `[1, 1000]` output (confirmed against the index-to-label mapping linked
  from https://huggingface.co/litert-community/MobileNet-v2's own model card).

- Preprocessing recipe (resize shorter side to 232 px bilinear, center-crop to
  224x224, scale to `[0, 1]`, normalize per-channel with ImageNet mean
  `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`, NCHW layout) is taken
  directly from the `mobilenet_v2.tflite` model card's own reference Python
  snippet (same URL as above) — this model was converted from a PyTorch Vision
  checkpoint, not Keras, so Keras's `preprocess_input` ([-1, 1] scaling) would
  have been the wrong recipe here.

# Test assets for `RunSegmentationTest`

- `selfie_test_img.png` — litert-community/MediaPipe-Selfie-Segmentation's own
  bundled test fixture on Hugging Face (Apache License 2.0), copied in here for
  the same reason as the MobileNet-v2 pairing above. The model itself
  (`selfie_multiclass.tflite`) is downloaded via
  `dotnet run scripts/download-models.cs -- --model selfie-multiclass-tflite`
  into `externals/models/tflite/litert-community__MediaPipe-Selfie-Segmentation/`
  — not committed as a binary asset, same convention as every other model this
  repo uses.

- This is MediaPipe's 6-class "Selfie Multiclass" body-part segmenter: a
  256x256x3 RGB input in `[0, 1]` (no mean/std normalization — MediaPipe's
  Image Segmenter task family shares this simpler preprocessing across its
  bundled segmentation models, unlike the ImageNet classifier above) produces a
  256x256x6 per-pixel confidence mask.

- The 6 class labels (`background, hair, body-skin, face-skin, clothes,
  others`, in that exact index order) are **not** a guess from a web page —
  the official model card PDF for this model family (linked from MediaPipe's
  docs) only documents the older 2-class binary variant, and no public page
  found during research gave the multiclass label order. They were instead
  extracted directly from this `.tflite` file's own embedded TFLite metadata:
  the file ends in a zip blob (a local file header + end-of-central-directory
  record in the file's very last bytes) containing a single `labels.txt` entry
  with exactly those 6 lines, one per class, in output-channel order. Found via
  Python's `zipfile` against the byte range located by searching for the
  `PK\x03\x04` / `PK\x05\x06` zip signatures near the end of the raw file.

# Test asset for `OcrText.RunTest` (the `--ocr` path)

- `ocr_test_text.png` — synthetic, generated for this repo (not from an external
  source): two lines of black-on-white text ("Hello LiteRT OCR 2026" / "The
  quick brown fox") rendered with SkiaSharp, with known ground truth, used to
  validate the detection+recognition pipeline deterministically end to end.
- The OCR models (`ppocrv6_small_det_640_fp32.tflite`,
  `ppocrv6_small_rec_320_fp32.tflite`, `characters.json`) are downloaded via
  `dotnet run scripts/download-models.cs -- --model ppocrv6-small-ocr-tflite`
  into `externals/models/tflite/litert-community__PP-OCRv6-Small-LiteRT/` — not
  committed as binary assets, same convention as every other model this repo
  uses. litert-community/PP-OCRv6-Small-LiteRT (Apache License 2.0, inherited
  from PaddlePaddle/PP-OCRv6_small_det+rec_safetensors), confirmed live on
  Hugging Face 2026-12-23.
- This is PaddleOCR-v6-small's two-stage pipeline: a DB/DBNet text-detection
  model (640x640 RGB in, 640x640 single-channel probability map out) followed
  by a CTC text-recognition model (48-tall/320-wide RGB in, [40 timesteps x
  18710 classes] out), decoded against `characters.json`'s 18,710-entry
  vocabulary (index 0 is the literal string `"blank"`, the CTC blank class).
  Preprocessing/postprocessing recipes (det: ImageNet mean/std normalize,
  same as the classification recipe above; rec: `(pixel/255 - 0.5)/0.5`) were
  confirmed directly against PaddlePaddle/PaddleOCR's own
  `ppocr/data/imaug/operators.py` and `rec_img_aug.py` source on GitHub
  (Apache License 2.0), not guessed. `OcrText.cs`'s own header comment
  documents a deliberate simplification: axis-aligned detected boxes, not full
  DBPostProcess's rotated min-area quadrilaterals (no OpenCV/pyclipper
  equivalent in this stack) — validated end to end against `ocr_test_text.png`
  (both lines detected and recognized character-for-character correctly,
  scores 0.96/0.93) and smoke-tested (runs without error, 0 false-positive
  boxes) against a real, cluttered photo with only small/angled background
  text.

# Test asset for `SpeechRecognition.RunTest` (the `--asr` path)

- `audio_sample.wav` — copied unmodified from
  `externals/native/LiteRT-LM-main/support/preprocessor/testdata/audio_sample.wav`
  (Google's own vendored LiteRT-LM test fixture, Apache License 2.0, already
  checked out in this repo as part of the LiteRT-LM-main source tree). 16 kHz
  mono 16-bit PCM, ~5.76s, with a near-silent lead-in/trail-off and a
  speech-shaped (non-steady) amplitude envelope in between -- consistent with
  real or TTS-recorded speech, not a synthetic tone, confirmed by inspecting
  its per-0.5s RMS envelope directly rather than assumed from the filename.
  No ground-truth transcript for this exact clip was found during this task's
  research, so the `--asr` test verifies the pipeline runs end to end (model
  loads, encode/decode both execute, a non-empty token sequence is produced and
  decoded to text) -- it does not independently verify transcript accuracy. See
  `docs/prompts/p20261212-1658-sample-smoke-test-tts-demo/cloud-frontier/anthropic-claude-code/sonnet-5/20261220-tts-stt-asr-runtime-support-report.md`
  for the full Tier-1 writeup, including which parts of the pipeline (mel
  front-end constants, decode token layout) are confirmed against
  litert-community/whisper-tiny's own model card versus a named, standard
  convention (e.g. the additive-causal-mask numeric values).
