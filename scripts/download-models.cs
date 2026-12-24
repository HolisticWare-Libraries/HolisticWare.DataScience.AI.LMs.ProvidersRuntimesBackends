#!/usr/bin/env -S dotnet --

/*
dotnet run scripts/download-models.cs -- --model mobilenet-tflite --force -v 2>&1 | tail -10)
*/
// #!/usr/bin/env dotnet run
// https://learn.microsoft.com/en-us/dotnet/core/sdk/file-based-apps
// https://learn.microsoft.com/en-us/dotnet/csharp/fundamentals/tutorials/file-based-programs

#:property TargetFrameworks=net11.0
#:property LangVersion=latest
#:property PublishAot=true

// problems!!
#:property ManagePackageVersionsCentrally=false
#:property ErrorLog=

#:package Figgle.Fonts@0.6.6
#:package Spectre.Console@0.57.0

using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Spectre.Console;

/*
    Downloads test models for this repo's inference backends --
    llama.cpp (GGUF), LiteRT (.tflite), LiteRT-LM (.litertlm), ONNX Runtime
    (.onnx), MNN (taobao-mnn's multi-file llm.mnn bundles) -- from Hugging
    Face into externals/models/<bucket>/<owner>__<repo>/<file>.

    See docs/prompts/p20261202-1707-download-models/claude-code-sonnet-5/20261202-download-models-script-gaps-report.md for the
    full model-availability analysis behind the seed table below: several
    models from the originating task (FastVLM 0.5B, Qwen3-TTS-0.6B,
    Kokoro-82M for llama.cpp) have no usable match in this repo's formats
    and are deliberately omitted rather than guessed at. Filenames are never
    hardcoded -- each entry's real file(s) are discovered at run time via
    the Hugging Face Hub API (siblings[].rfilename), since several repos
    shard/rename files in ways not safe to assume.

    The onnx/ bucket and the qwen2.5-1.5b-instruct-* entries across all four
    buckets were added to cover a single model available in every format
    this script/repo consumes, for cross-backend benchmarking -- see
    docs/prompts/p20261205-0803-model-in-different-formats/claude-code-sonnet-5/r01.md.
*/

string folder_from_project_root = "scripts/";
string filename = "download-models.cs";
string app = folder_from_project_root + filename;

string d_models_root = "externals/models";
string hfApiBase = "https://huggingface.co/api/models";
string hfResolveBase = "https://huggingface.co";

Dictionary<string, string> folders = new();

// ---------------------------------------------------------------------------
// Model catalog -- see docs/prompts/p20261202-1707-download-models/claude-code-sonnet-5/20261202-download-models-script-gaps-report.md
// for the availability research behind every row (and every omission) here.
// ---------------------------------------------------------------------------
List<ModelEntry> catalog = new()
{
    // ---- gguf/ (llama.cpp) ----
    new("qwen3.6-35b-a3b-gguf", "ggml-org/Qwen3.6-35B-A3B-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Q4_K_M", "mmproj-Qwen3.6-35B-A3B-Q8_0" }, Gated: false, Large: true, ExpectMultiple: true,
        Note: "~35B MoE (3B active); tens of GB even quantized -- opt-in only via --model or --include-large. Confirmed a single file, not sharded. Also grabs the Q8_0 multimodal projector (mmproj) for image input, since the repo has no Q4_K_M-quant mmproj to pair with the Q4_K_M text model -- llama.cpp mmproj files commonly don't need to match the base model's quant."),
    new("gemma-3n-e2b-gguf", "ggml-org/gemma-3n-E2B-it-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Q8_0" }, Gated: false, Large: false,
        Note: "Stand-in for the task's 'Gemma 4 E2B': no GGUF confirmed for Gemma 4 itself as of this writing. This repo only ships f16/Q8_0 (no Q4_K_M), confirmed via --dry-run; Q8_0 picked as the smaller of the two."),
    new("gemma-3n-e4b-gguf", "ggml-org/gemma-3n-E4B-it-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Q8_0" }, Gated: false, Large: false,
        Note: "Stand-in for the task's 'Gemma 4 E4B' -- see gemma-3n-e2b-gguf."),
    new("smollm3-3b-gguf", "ggml-org/SmolLM3-3B-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Q4_K_M" }, Gated: false, Large: false,
        Note: "Official ggml-org GGUF (SmolLM3-Q4_K_M.gguf) -- an earlier pass of this catalog incorrectly used a community bartowski quant, having missed this official repo."),
    new("lfm2.5-2.6b-gguf", "LiquidAI/LFM2.5-2.6B-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Q4_K_M" }, Gated: false, Large: false,
        Note: "Official LiquidAI GGUF."),
    new("qwen2.5-1.5b-instruct-gguf", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "q4_k_m" }, Gated: false, Large: false,
        Note: "Official Qwen GGUF, picked for 4-format parity: this exact checkpoint also has a raw .tflite and a .litertlm in litert-community/Qwen2.5-1.5B-Instruct and an ONNX export in onnx-community/Qwen2.5-1.5B-Instruct (see qwen2.5-1.5b-instruct-tflite/-litertlm/-onnx below) -- confirmed live via the HF API, see docs/prompts/p20261205-0803-model-in-different-formats/claude-code-sonnet-5/r01.md."),
    new("kokoro-82m-gguf", "ggml-org/Kokoro-82M-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Kokoro-82M-F32.gguf", "mmproj-Kokoro-82M-F16.gguf" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "Corrects the 'Kokoro-82M (gguf) -- NOT consumable' omission note near the bottom of this catalog: that note is about a different, stale community repo (simonfxr/kokoro.cpp-GGUF, for a separate 'kokoro.cpp' project). This official ggml-org/Kokoro-82M-GGUF repo is a real llama.cpp/libmtmd TTS model -- confirmed live via the HF API and against llama.cpp's own docs/multimodal/tts.md (see docs/prompts/p20261212-1658-sample-smoke-test-tts-demo/cloud-frontier/anthropic-claude-code/sonnet-5/20261220-correction-llamacpp-tts-capability.md). Backbone (~62 MB, F32) + mmproj (~208 MB, F16); both files are required together -- llama-tts's '-m'/'-mm' args, mirrored by this repo's MtmdContext/LlamaModel TTS snippet. NOT the model this repo's own TTS snippet actually drives end to end (see soprano-1.1-80m-gguf below) -- per docs/multimodal/tts.md, Kokoro needs a text-to-phoneme step run through the model's Jinja 'tts' chat template (common_chat_get_tts_prompt, common/jinja), which lives in llama.cpp's 'common' library -- deliberately not built here (this repo's overlay keeps LLAMA_BUILD_COMMON off; only the narrower LLAMA_BUILD_MTMD=ON library was added). Kept as a correct, independently useful catalog entry regardless."),
    new("soprano-1.1-80m-gguf", "ggml-org/Soprano-1.1-80M-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Soprano-1.1-80M-Q8_0.gguf", "mmproj-Soprano-1.1-80M-F16.gguf" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "The model this repo's own TTS snippet (MtmdContext + MtmdGenAudio, driven directly off libmtmd's plain C API, no 'common'/Jinja dependency) actually drives end to end. Per llama.cpp's docs/multimodal/tts.md, Soprano takes a normalized English prompt directly ('--temp 0', fixed voice, no --tts-speaker-file, no chat-template/g2p step) -- unlike Kokoro (see the kokoro-82m-gguf entry above), which needs a Jinja-templated text-to-phoneme pass this repo does not build. Confirmed live via the HF API. Backbone (~85 MB, Q8_0) + mmproj (~61 MB, F16)."),
    new("qwen3-asr-0.6b-gguf", "ggml-org/Qwen3-ASR-0.6B-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Qwen3-ASR-0.6B-Q8_0.gguf", "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "The model this repo's own STT/ASR snippet (MtmdContext + MtmdAsr, libmtmd's audio-*input* path -- a different pipeline from the TTS one above, but the same native library) drives end to end. Listed in llama.cpp's docs/multimodal.md as an ordinary 'Audio model' (the chunked mtmd_tokenize/mtmd_helper_eval_chunks path tools/mtmd/mtmd-cli.cpp itself uses), not the newer EXPERIMENTAL realtime mtmd_audio_stream_* API. Its own chat template (models/templates/Qwen3-ASR.jinja) is plain ChatML role-tagging with no per-word algorithm, unlike Kokoro's TTS g2p step -- so this repo reproduces it by hand instead of needing llama.cpp's Jinja 'common' library (confirmed against common/chat.cpp's common_chat_get_asr_prompt and tools/server/server-chat.cpp's message-building code, which skips the system turn entirely when it's empty, as it is for this model with no extra context text). Confirmed live via the HF API. Backbone (~805 MB, Q8_0) + mmproj (~214 MB, Q8_0). NOTE: loading this mmproj crashes this repo's .NET host (native heap corruption at mtmd_init_from_file, reproduces identically for ultravox-0.5-1b-gguf and voxtral-mini-3b-gguf below too -- NOT specific to this model's qwen3a preprocessor). An isolated pure-C++ process against the same compiled dylib does not reproduce the crash, which rules out a struct-ABI/layout bug but -- per a 2026-12-21 correction after an independent Codex review -- does NOT by itself prove this binding's own interop code is uninvolved; see docs/prompts/p20261212-1658-sample-smoke-test-tts-demo/cloud-frontier/anthropic-claude-code/sonnet-5/20261221-llamacpp-stt-mtmd-binding-report-addendum-dotnet-isolation.md for the full, corrected evidence)."),
    new("ultravox-0.5-1b-gguf", "ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Llama-3.2-1B-Instruct-Q4_K_M.gguf", "mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf" }, Gated: false, Large: true, ExpectMultiple: true,
        Note: "Audio-input (ASR/audio-understanding) STT test for this repo's MtmdContext + MtmdAsr snippet. Originally picked as a control to rule out a qwen3a-specific preprocessor bug (Ultravox uses PROJECTOR_TYPE_ULTRAVOX, routed by tools/mtmd/mtmd.cpp's init_audio() to the older, far more heavily-exercised mtmd_audio_preprocessor_whisper, not qwen3-asr-0.6b-gguf's qwen3a one) -- but it crashes this repo's .NET host identically, so the crash is not confined to either preprocessor (see that entry's note for the full finding, corrected 2026-12-21 per an independent Codex review: the pure-C++ isolation test clears a struct-ABI bug but does not by itself clear this binding's SafeHandle/interop boundary). Marked Large: a combined ~2.2 GB download for a model that currently cannot be used end to end on this host should be opt-in, not part of a default --model-less run. Confirmed live via the HF API. Backbone (~808 MB, Llama-3.2-1B Q4_K_M) + mmproj (~1.37 GB, F16; no smaller mmproj quant exists in this repo)."),
    new("voxtral-mini-3b-gguf", "ggml-org/Voxtral-Mini-3B-2507-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Voxtral-Mini-3B-2507-Q4_K_M.gguf", "mmproj-Voxtral-Mini-3B-2507-Q8_0.gguf" }, Gated: false, Large: true, ExpectMultiple: true,
        Note: "A third audio-input STT test, same reason as ultravox-0.5-1b-gguf above: PROJECTOR_TYPE_VOXTRAL also routes to mtmd_audio_preprocessor_whisper in tools/mtmd/mtmd.cpp's init_audio(). Mistral's own audio-capable model, distinct from Ultravox's architecture, so a useful third data point -- also crashes this repo's .NET host identically to the other two (see qwen3-asr-0.6b-gguf's note for the full finding and its 2026-12-21 correction). Marked Large for the same reason as ultravox-0.5-1b-gguf: a combined ~3.2 GB opt-in download, not a default one, for a currently non-functional path. Confirmed live via the HF API. Backbone (~2.47 GB, Q4_K_M) + mmproj (~716 MB, Q8_0)."),
    new("smolvlm-500m-instruct-gguf", "ggml-org/SmolVLM-500M-Instruct-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "SmolVLM-500M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "Vision-input OCR/VLM test for this repo's MtmdContext + MtmdOcr snippet (text-from-image-extraction task's Phase 4). Listed in llama.cpp's docs/multimodal.md; uses the 'idefics3' projector type -- the standard mtmd_tokenize/mtmd_helper_eval_chunks chunked path, same as the audio-input models above, not a special one. Its own chat template (LLM_CHAT_TEMPLATE_SMOLVLM in src/llama-chat.cpp, confirmed from both that source and the model's own GGUF-baked Jinja chat_template metadata) is '<|im_start|>User: {content}<end_of_utterance>\\nAssistant:' for a single user turn -- reproduced by hand via LlamaModel.ApplyChatTemplate, same approach as qwen3-asr-0.6b-gguf's ChatML. Confirmed live via the HF API. Backbone (~417 MB, Q8_0) + mmproj (~104 MB, Q8_0). NOTE: mtmd_init_from_file for this mmproj crashes this repo's .NET host with the exact same native heap-corruption abort as the three audio-input models above (confirmed via lldb: identical 'malloc: *** error for object ...: pointer being freed was not allocated'), extending that bug from audio-only to vision too -- confirmed NOT a log-message-length artifact (MtmdContext.SilenceLogging silences every mtmd log line and the crash still happens) and confirmed to not reproduce in the same pure-C++ isolation harness (tmp/scripts/MtmdCrashRepro/repro.cpp) that also never crashes for the three audio models; see docs/prompts/p20261223-1000-ocr-text-from-image-all-runtimes/cloud-frontier/anthropic-claude-code/sonnet-5/ for the full Phase 4 report."),
    new("qwen2-vl-2b-instruct-gguf", "ggml-org/Qwen2-VL-2B-Instruct-GGUF", "gguf",
        new[] { ".gguf" }, new[] { "Qwen2-VL-2B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "A second, architecturally distinct vision-input OCR/VLM test for MtmdOcr, picked specifically to rule out whether smolvlm-500m-instruct-gguf's crash (below) was specific to its 'idefics3' projector -- Qwen2-VL uses its own distinct projector/vision-encoder architecture entirely (confirmed via its load_hparams log: image_min_pixels/image_max_pixels/n_merge fields smolvlm's idefics3 projector doesn't have). It is NOT: the crash reproduces identically for this model too (confirmed via a real .NET-host run, same exit 134 / same point in the load sequence), while the same pure-C++ isolation harness again succeeds cleanly for it -- extending the 'native code behaves differently purely based on which process calls it' finding to a second vision architecture, on top of the three audio ones and the first vision one. Good general OCR/document-understanding reputation independent of this repo's blocker. Confirmed live via the HF API. Backbone (~940 MB, Q4_K_M) + mmproj (~677 MB, Q8_0)."),

    // ---- tflite/ (LiteRT) ----
    new("mobilenet-tflite", "litert-community/MobileNet-v2", "tflite",
        new[] { ".tflite" }, new[] { "mobilenet_v2.tflite" }, Gated: false, Large: false,
        Note: "Clean native .tflite match -- the one requested model genuinely shipped as plain LiteRT. The repo also ships 3 quantized/NPU-specific variants (wi8, int8-channelwise, Google Tensor G5); the pattern narrows to just the baseline float file."),
    new("selfie-multiclass-tflite", "litert-community/MediaPipe-Selfie-Segmentation", "tflite",
        new[] { ".tflite" }, new[] { "selfie_multiclass.tflite" }, Gated: false, Large: false,
        Note: "6-class body-part segmentation (MediaPipe Image Segmenter family): per-pixel background/hair/body-skin/face-skin/clothes/others masks, 256x256x3 RGB [0,1] input -- confirmed via this exact .tflite's own embedded TFLite metadata (zip-packed labels.txt at the end of the file), not a guess. The repo also ships a .pth (PyTorch, irrelevant) and a bundled test_img.png fixture."),
    new("moonshine-tiny-tflite", "UsefulSensors/moonshine", "tflite",
        new[] { ".tflite", ".tfl" }, new[] { "tflite/tiny" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "Multi-file bundle (encoder/decoder(_initial)/preprocessor) under tflite/tiny/ -- every matching file is downloaded together; the only entry in this catalog that intentionally expects more than one match."),
    new("moonshine-tiny-tokenizer", "UsefulSensors/moonshine", "tflite",
        new[] { ".json" }, new[] { "ctranslate2/tiny/vocabulary.json" }, Gated: false, Large: false,
        Note: "moonshine-tiny-tflite's 4 .tfl graphs ship no tokenizer of their own. This repo's CTranslate2 export bundle carries one as a flat JSON array of 32768 SentencePiece-with-byte-fallback piece strings indexed by id (ids 0/1/2 = <unk>/<s>/</s>, confirmed directly against this exact file -- see TestUseCasesConsumers.LiteRT's Speech/MoonshineTokenizer.cs for the full decode algorithm and citations). Deliberately skips this repo's tokenizer.json (the full ~2 MB BPE-merge file) -- vocabulary.json alone is sufficient for decode-only use and keeps this entry small."),
    new("whisper-tiny-tflite", "litert-community/whisper-tiny", "tflite",
        new[] { ".tflite" }, new[] { "30s_f32.tflite" }, Gated: false, Large: false,
        Note: "An earlier pass of this catalog used ggerganov/whisper.cpp's '.bin' ggml file mislabeled under the gguf/ bucket -- that file isn't consumable by this repo's llama.cpp interop at all (whisper.cpp is a separate project from llama.cpp despite sharing the ggml backend) and --format gguf shouldn't ever return a non-GGUF file. Replaced with this repo's genuine plain .tflite build; narrows past ~15 MediaTek/Qualcomm hardware-specific variants to the base float32 file."),
    new("whisper-tiny-tokenizer", "openai/whisper-tiny", "tflite",
        new[] { ".json" }, new[] { "vocab.json", "added_tokens.json" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "Standalone .tflite files from litert-community/whisper-tiny (above) ship no tokenizer of their own -- confirmed via that repo's own README, which says the host app must supply 'BPE detokenization' itself; the .litertlm bundle variant embeds one, the plain .tflite does not. This is the standard Whisper multilingual BPE vocab (51,865 ids: 50,258 base GPT-2-style byte-level pieces in vocab.json + 1,607 added special/language/timestamp tokens in added_tokens.json, id ranges confirmed directly against this exact HF repo's files) shared by every multilingual Whisper checkpoint (tiny/base/small/medium), not something whisper-tiny-specific -- openai/whisper-tiny is simply the canonical, smallest upstream repo that ships it as plain JSON rather than a packed tokenizer.json. Lands at externals/models/tflite/openai__whisper-tiny/ (a different repo owner than litert-community/whisper-tiny, hence a separate folder) and is read from there explicitly by TestUseCasesConsumers.LiteRT's Speech snippet."),
    new("ppocrv6-small-ocr-tflite", "litert-community/PP-OCRv6-Small-LiteRT", "tflite",
        new[] { ".tflite", ".json" }, new[] { "ppocrv6_small_det_640_fp32.tflite", "ppocrv6_small_rec_320_fp32.tflite", "characters.json" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "PaddleOCR-v6-small text-detection (DB/DBNet, 640x640 fp32) + text-recognition (CTC, 320px-wide fp32) pair, plus the 18,710-entry CTC character vocabulary. Confirmed live on Hugging Face (Apache-2.0, inherited from PaddlePaddle/PP-OCRv6_small_det+rec_safetensors). The repo also ships 640/960px-wide rec variants and a _webgpu rec build (browser-only); this narrows to the smallest default rec width and the one det resolution offered."),
    new("qwen2.5-1.5b-instruct-tflite", "litert-community/Qwen2.5-1.5B-Instruct", "tflite",
        new[] { ".tflite" }, new[] { "multi-prefill-seq_q8_ekv1280" }, Gated: false, Large: false,
        Note: "One of only a few litert-community LLM conversions that still ships a raw classic .tflite graph for a full text model -- most newer litert-community conversions (e.g. qwen2.5-1.5b-instruct-litertlm's own repo) ship .litertlm only. Narrows past the repo's f32/seq128 variants and .task bundles to the quantized multi-prefill file. IMPORTANT: AppConsole.LiteRT binds the plain LiteRT C API, a raw tensor-in/tensor-out interpreter with no tokenizer/generation concept -- this file can only be exercised as a forward-pass smoke test (load + run + check output shape), not real text generation. See qwen2.5-1.5b-instruct-litertlm for the format that can actually chat."),

    // ---- litertlm/ (LiteRT-LM) ----
    new("gemma-4-e2b-litertlm", "litert-community/gemma-4-E2B-it-litert-lm", "litertlm",
        new[] { ".litertlm", ".task" }, new[] { "it.litertlm" }, Gated: false, Large: false,
        Note: "The task's actual 'Gemma 4 E2B', confirmed on Hugging Face. The repo ships ~10 hardware-specific variants (gpu/web/Tensor/Qualcomm/Intel NPU); pattern narrows to the plain CPU default."),
    new("gemma-4-e4b-litertlm", "litert-community/gemma-4-E4B-it-litert-lm", "litertlm",
        new[] { ".litertlm", ".task" }, new[] { "it.litertlm" }, Gated: false, Large: false,
        Note: "E4B counterpart -- repo name inferred from the E2B naming convention, confirmed to exist via --dry-run. See gemma-4-e2b-litertlm for why the pattern narrows to the plain default variant."),
    new("functiongemma-litertlm", "litert-community/functiongemma-270m-ft-mobile-actions", "litertlm",
        new[] { ".litertlm", ".task" }, new[] { "mobile_actions_q8" }, Gated: true, Large: false,
        Note: "litert-community's fine-tuned mirror; the upstream google/functiongemma-270m-it base repo is gated (auto-approved) -- marked gated here too since this mirror's own access policy wasn't independently confirmed. Pattern narrows past 2 hardware-specific (Tensor G5/G6) variants to the generic quantized default."),
    new("smollm3-3b-litertlm", "litert-community/SmolLM3-3B", "litertlm",
        new[] { ".litertlm", ".task" }, new[] { "3B.litertlm" }, Gated: false, Large: false,
        Note: "Official litert-community conversion. Pattern picks the base file over the repo's second, pre-quantized '_q4_block32_ekv4096' variant."),
    new("fastvlm-0.5b-litertlm", "litert-community/FastVLM-0.5B", "litertlm",
        new[] { ".litertlm", ".task" }, new[] { "FastVLM-0.5B.litertlm" }, Gated: false, Large: false,
        Note: "An earlier pass of this catalog's report incorrectly claimed no .litertlm build existed for FastVLM -- it does; this picks the general build over the repo's 2 Qualcomm-chip-specific (sm8750/sm8850) variants."),
    new("lfm2.5-2.6b-litertlm", "litert-community/LFM2.5-2.6B", "litertlm",
        new[] { ".litertlm", ".task" }, new[] { "int8.litertlm" }, Gated: false, Large: false,
        Note: "An earlier pass of this catalog's report said this wasn't confirmed present -- it is; this picks the plain int8 build over the repo's int4 and '_v0200' re-releases of both."),
    new("qwen3-tts-0.6b-litertlm", "litert-community/Qwen3-TTS-12Hz-0.6B-Base", "litertlm",
        new[] { ".litertlm", ".task" }, new[] { "int8_v2.litertlm" }, Gated: false, Large: false,
        Note: "An earlier pass of this catalog's report said no .litertlm conversion existed for Qwen3-TTS -- it does (the repo's older per-component .tflite files now sit under its legacy/ folder); this picks the current int8_v2 bundle over int4/int4_v2/int8."),
    new("kokoro-82m-litertlm", "litert-community/Kokoro-82M", "litertlm",
        new[] { ".litertlm", ".task" }, new[] { "int8_fp16.litertlm" }, Gated: false, Large: false,
        Note: "An earlier pass of this catalog's report said no .litertlm artifact existed for Kokoro-82M -- it does (the repo's older .tflite preview now sits under its legacy/ folder); this picks the CPU int8/fp16 build over the GPU variant. Distinct from (and does not replace) the correctly-omitted kokoro.cpp-specific GGUF below -- that one is still not consumable by this repo's llama.cpp interop."),
    new("qwen2.5-1.5b-instruct-litertlm", "litert-community/Qwen2.5-1.5B-Instruct", "litertlm",
        new[] { ".litertlm" }, new[] { "multi-prefill-seq_q8_ekv4096" }, Gated: false, Large: false,
        Note: "Same repo as qwen2.5-1.5b-instruct-tflite above -- one of the rare litert-community repos carrying both a raw .tflite graph and a .litertlm bundle for the same checkpoint, which (together with the gguf and onnx entries for the same model) is what makes 4-format parity possible for this benchmark model. Narrows past the repo's f32 variant to the quantized multi-prefill file."),
    new("paddleocr-vl-1.6-litertlm", "litert-community/PaddleOCR-VL-1.6", "litertlm",
        new[] { ".litertlm" }, new[] { "PaddleOCR-VL-1.6.litertlm" }, Gated: false, Large: true, ExpectMultiple: false,
        Note: "Dedicated-OCR-via-VLM model for LiteRTLM's OcrText (Phase 3 of the text-from-image-extraction task) -- a self-contained fast_vlm bundle (SigLIP-class vision encoder + ERNIE-4.5-0.3B decoder, tokenizer/template baked in, no separate config/vocab files). Apache-2.0, inherited from PaddlePaddle/PaddleOCR-VL-1.6 (confirmed live on Hugging Face 2026-12-23). Picks the plain fp16-decoder file (1.39GB) over the repo's PaddleOCR-VL-1.6_decoder_int8.litertlm sibling (1.04GB, int8 decoder -- faster/smaller on CPU, same vision tower); either works, this one was not yet empirically compared against the int8 one for this task. README documents the image contract precisely: input is resized to a fixed 560x560 by the runtime itself (so extreme aspect ratios distort), and this is a task-prompted model, not free-form chat -- 'OCR:' selects text recognition, 'Table Recognition:'/'Formula Recognition:'/'Chart Recognition:'/'Spotting:'/'Seal Recognition:' select other tasks; a generic instruction like 'describe this image' returns nothing. The README's own baked-in prompt template is '<|begin_of_sentence|>User: <image>PROMPT\\nAssistant:\\n', but the official litert-lm CLI's own exposed contract is a bare task prompt ('--prompt \"OCR:\"') with no visible template/placeholder typing required from the caller -- OcrText.cs passes the bare task prompt for this reason, on the assumption the engine applies this templating internally from the file's own baked generation config (same mechanism that already lets this repo's plain-text .litertlm models work without this binding manually constructing a chat template); this is flagged as unconfirmed-until-empirically-tested in that file's own header comment."),

    // ---- onnx/ (ONNX Runtime) ----
    new("qwen2.5-1.5b-instruct-onnx", "onnx-community/Qwen2.5-1.5B-Instruct", "onnx",
        new[] { ".onnx", ".json", ".txt" },
        new[] { "model_quantized.onnx", "config.json", "generation_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt" },
        Gated: false, Large: false, ExpectMultiple: true,
        Note: "First entry in this new onnx/ bucket (consumed by AppConsole.ONNX). Picks the dynamic int8 'quantized' weight file (avoids the bnb4/q4 custom-op path the repo's other quant variants use) plus every sibling tokenizer/config file AppConsole.ONNX's Microsoft.ML.Tokenizers-based loading needs -- unlike .gguf/.litertlm, a plain Optimum ONNX export is not self-contained. Completes 4-format coverage for Qwen2.5-1.5B-Instruct alongside the gguf/tflite/litertlm entries above; see the report referenced at the top of this file for the full per-format research. NOTE: this actually resolves to 9 files, not 8 -- the 'config.json' pattern is matched via Contains (same as every other pattern in this catalog), so it also catches this repo's 'quantize_config.json' as an incidental side effect, not a listed target. Harmless (a small, unused-but-present quantization-metadata file) and left as-is rather than special-cased, since an exact-match mode would change this file's shared Contains-based matching for every other catalog entry, several of which rely on it being a substring match (e.g. the gguf bucket's 'mmproj-Qwen3.6-35B-A3B-Q8_0')."),
    new("ppocrv6-small-det-onnx", "PaddlePaddle/PP-OCRv6_small_det_onnx", "onnx",
        new[] { ".onnx", ".yml" }, new[] { "inference.onnx", "inference.yml" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "Text-detection half of the PP-OCRv6-small OCR pair, for TestUseCasesConsumers.ONNX's OcrText.RunTest. Apache-2.0, confirmed live on Hugging Face (same PaddlePaddle org as the det+rec safetensors checkpoint this repo's litert-community LiteRT variant is quantized from -- see the ppocrv6-small-ocr-tflite entry above). inference.yml is pulled alongside the weights for its embedded PostProcess config (thresholds), though OcrText.cs's own constants are used directly rather than parsed from it."),
    new("ppocrv6-small-rec-onnx", "PaddlePaddle/PP-OCRv6_small_rec_onnx", "onnx",
        new[] { ".onnx", ".yml" }, new[] { "inference.onnx", "inference.yml" }, Gated: false, Large: false, ExpectMultiple: true,
        Note: "Text-recognition half of the pair above. This repo does not ship a standalone character-dictionary file (unlike the LiteRT variant's characters.json) -- its CTC vocabulary is embedded inline in inference.yml's PostProcess.character_dict instead (confirmed via direct fetch: inference.yml here is 150KB, versus ~0.9KB for the det model's, because of this). OcrText.cs reuses the already-downloaded litert-community/PP-OCRv6-Small-LiteRT characters.json rather than parsing YAML for this, since that LiteRT repo's own HF metadata declares PaddlePaddle/PP-OCRv6_small_rec_safetensors as its base_model -- the same safetensors lineage this ONNX export is converted from -- and the class count was confirmed to match empirically before relying on it (see OcrText.cs's header comment)."),

    // ---- mnn/ (MNN) ----
    // Both entries already downloaded by hand and validated end to end
    // (real builds, real streamed text generation) against the new
    // mnn_llm_c_api shim -- see docs/prompts/p20261224-1450-MNN-bindings-
    // native-build/cloud-frontier/anthropic-claude-code/sonnet-5/. A
    // taobao-mnn model bundle is NOT self-contained the way a .gguf is: it
    // ships as several sibling files (a small llm_config.json/config.json
    // pair, the llm.mnn graph + llm.mnn.weight + llm.mnn.json, a tokenizer
    // file, and an embeddings_bf16.bin) that must all be downloaded
    // together -- same shape as the onnx/ bucket above, not gguf/litertlm's
    // single-file convention.
    new("smollm2-135m-instruct-mnn", "taobao-mnn/SmolLM2-135M-Instruct-MNN", "mnn",
        new[] { ".json", ".mnn", ".weight", ".txt", ".bin" }, Patterns: null,
        Gated: false, Large: false, ExpectMultiple: true,
        Note: "Smallest MNN-LLM bundle available from taobao-mnn -- picked first to prove the whole native pipeline (build + shim + real generation) cheaply before trying a larger model. Confirmed exactly 7 files match: config.json, llm_config.json, llm.mnn, llm.mnn.json, llm.mnn.weight, tokenizer.txt, embeddings_bf16.bin. Its ChatMessages-based chat template renders as the raw unwrapped user message (not the <|im_start|>/<|im_end|> wrapping dump_config() shows as this model's own configured prompt_template) and mnn_llm_response_chat_stream produces no streamed output for it, while the plain string-prompt path (mnn_llm_response_stream) works correctly -- confirmed not a shim bug (reproduced on a fresh handle, single message) and confirmed NOT general by cross-testing qwen2.5-0.5b-instruct-mnn below, which renders and streams chat responses correctly. Root cause not yet isolated past 'this specific model export' -- treat ChatMessages-based multi-turn chat on this bundle as unsupported until that is understood."),
    new("qwen2.5-0.5b-instruct-mnn", "taobao-mnn/Qwen2.5-0.5B-Instruct-MNN", "mnn",
        new[] { ".json", ".mnn", ".weight", ".mtok", ".bin" }, Patterns: null,
        Gated: false, Large: false, ExpectMultiple: true,
        Note: "Second MNN-LLM bundle, used to confirm the ChatMessages/chat-template anomaly seen on smollm2-135m-instruct-mnn (above) is model-specific, not a general MNN or shim limitation: both apply_chat_template_messages() (full <|im_start|>system/user/assistant<|im_end|> rendering) and mnn_llm_response_chat_stream (real streamed answers, e.g. a correct '2+2 equals 4...' reply) work correctly on this model. Resolves to 9 files, not 7 -- this repo also ships export_args.json and refresh_metadata.json alongside the usual config.json/llm_config.json/llm.mnn.json trio, all caught by the shared '.json' extension match (same incidental-match situation as this file's own onnx bucket entries, e.g. qwen2.5-1.5b-instruct-onnx's quantize_config.json note above); harmless small metadata files, left as-is rather than special-cased. Also includes llm.mnn, llm.mnn.weight, tokenizer.mtok (a different tokenizer file format/extension than smollm2-135m-instruct-mnn's tokenizer.txt -- both are this bundle's own tokenizer, just packaged differently per model), and embeddings_bf16.bin."),

    // ---- Deliberately omitted (see docs/prompts/p20261202-1707-download-models/claude-code-sonnet-5/20261202-download-models-script-gaps-report.md) ----
    // FastVLM 0.5B (gguf)    -- no general-purpose GGUF (only SpacemiT hardware-specific); CoreML/MLX only otherwise.
    // Qwen3-TTS-0.6B (gguf)  -- community GGUF exists but split across backbone+codec+speaker-encoder, no official single-file GGUF; too fragmented to auto-assemble.
    // Kokoro-82M (gguf)      -- CORRECTED 2026-12-20: this note used to say the only known GGUF (simonfxr/kokoro.cpp-GGUF)
    //                          targeted a separate 'kokoro.cpp' project and was not consumable here. That is still true of
    //                          THAT repo, but it is not the whole picture -- llama.cpp itself gained real libmtmd-based TTS
    //                          support (tools/tts, docs/multimodal/tts.md) and ggml-org publishes an official GGUF for this
    //                          exact model (ggml-org/Kokoro-82M-GGUF, confirmed live via the HF API). See the
    //                          kokoro-82m-gguf catalog entry above, now added instead of omitted.
};

// A bare invocation (no flags at all) must never start downloading several
// multi-gigabyte files by surprise -- require an explicit choice (even just
// --list or --dry-run) before anything network-bound happens.
if (args.Length == 0)
{
    PrintHelp();
    Environment.Exit(0);
}

Options options = ParseArgs(args);
ValidateFilters(options, catalog);
EnsureRunningFromRepoRoot();
Initialize();

List<ModelEntry> selected = SelectEntries(catalog, options);

if (options.List)
{
    // --list is a free, no-network operation -- show the whole catalog
    // (including "large" entries) whenever no explicit --model filter was
    // given, so it actually matches PrintHelp()'s claim that --list shows
    // every known id. An explicit --model/--format filter still narrows the
    // listing, same as a real run would.
    List<ModelEntry> listEntries = options.ModelFilter is null
        ? SelectEntries(catalog, options with { IncludeLarge = true })
        : selected;
    PrintCatalogTable(listEntries);
    Environment.Exit(0);
}

// Large enough that even a multi-GB file on a slow connection won't be cut
// off by HttpClient's own end-to-end timeout (which, unlike a per-read
// inactivity timeout, keeps counting down during a slow-but-live transfer
// even with ResponseHeadersRead). A genuinely stuck connection is still
// caught by resume-on-retry rather than by this firing early.
using HttpClient client = new() { Timeout = TimeSpan.FromHours(6) };
client.DefaultRequestHeaders.UserAgent.ParseAdd("download-models.cs/1.0");

// A dedicated non-redirecting client for metadata HEAD probes: the
// resolve/main endpoint 302s to a per-blob CDN URL, and the CDN's own ETag
// is an unrelated storage-layer identifier (confirmed live: HF's Xet
// backend's internal content hash, not the file's real content hash) --
// X-Linked-ETag/X-Linked-Size, the values that actually match the
// downloaded bytes, are only present on this first hop, so it must not be
// auto-followed the way the real download (via `client` above) is.
using HttpClient metaClient = new(new HttpClientHandler { AllowAutoRedirect = false }) { Timeout = TimeSpan.FromMinutes(1) };
metaClient.DefaultRequestHeaders.UserAgent.ParseAdd("download-models.cs/1.0");

if (options.Token is not null)
{
    client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", options.Token);
    metaClient.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", options.Token);
}

(int downloaded, int skipped, int unresolved, int failed) = await RunAsync(client, metaClient, selected, options);

Console.WriteLine(new string('-', 120));
Console.WriteLine($"Done. downloaded={downloaded} skipped(up-to-date)={skipped} unresolved={unresolved} failed={failed}");
if (!options.DryRun && downloaded == 0 && failed == 0 && skipped == 0 && unresolved == 0)
{
    Console.WriteLine("Nothing was selected -- check --model/--format filters, or run --list to see every known id.");
}

Environment.Exit(failed > 0 || unresolved > 0 ? 1 : 0);

// ---------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------

List<ModelEntry> SelectEntries(List<ModelEntry> all, Options o)
{
    IEnumerable<ModelEntry> q = all;

    if (o.ModelFilter is not null && !o.ModelFilter.Contains("all"))
    {
        q = q.Where(e => o.ModelFilter.Contains(e.Id));
    }
    else
    {
        // No explicit --model filter (or "--model all"): every entry except
        // ones marked Large, unless --include-large opts them in. An
        // explicit --model <id> for a Large entry always bypasses this --
        // see the branch above.
        q = q.Where(e => !e.Large || o.IncludeLarge);
    }

    if (o.FormatFilter is not null)
    {
        q = q.Where(e => o.FormatFilter.Contains(e.Bucket));
    }

    return q.ToList();
}

// A typo'd --model/--format value would otherwise just filter every row out
// of the catalog, and a run that downloads nothing still exits 0 -- looking
// like a successful no-op. Fail loudly instead, before any network call
// (mirrors native-artifacts-deploy.cs's ValidateFilters).
void ValidateFilters(Options o, List<ModelEntry> all)
{
    HashSet<string> knownIds = all.Select(e => e.Id).ToHashSet(StringComparer.OrdinalIgnoreCase);
    knownIds.Add("all");
    HashSet<string> knownBuckets = all.Select(e => e.Bucket).ToHashSet(StringComparer.OrdinalIgnoreCase);

    void Check(string flag, HashSet<string>? filter, HashSet<string> known)
    {
        if (filter is null)
        {
            return;
        }
        List<string> unknown = filter.Where(v => !known.Contains(v)).ToList();
        if (unknown.Count > 0)
        {
            Console.Error.WriteLine($"ERROR: unknown {flag} value(s): {string.Join(", ", unknown)}");
            Console.Error.WriteLine($"    known values: {string.Join(", ", known.OrderBy(v => v, StringComparer.OrdinalIgnoreCase))}");
            Environment.Exit(1);
        }
    }

    Check("--model", o.ModelFilter, knownIds);
    Check("--format", o.FormatFilter, knownBuckets);
}

// ---------------------------------------------------------------------------
// Discovery + download
// ---------------------------------------------------------------------------

async Task<(int Downloaded, int Skipped, int Unresolved, int Failed)> RunAsync(HttpClient client, HttpClient metaClient, List<ModelEntry> entries, Options o)
{
    int downloaded = 0, skipped = 0, unresolved = 0, failed = 0;

    foreach (ModelEntry entry in entries)
    {
        Console.WriteLine(new string('-', 120));
        Console.WriteLine($"{entry.Id}  [{entry.Bucket}]  {entry.RepoId}");
        if (o.Verbose)
        {
            Console.WriteLine($"    note: {entry.Note}");
        }
        if (entry.Gated && o.Token is null)
        {
            Console.WriteLine("    warning: this repo is expected to be gated -- pass --token or set HF_TOKEN if the request below fails with 401/403.");
        }

        List<HfSibling>? siblings;
        try
        {
            siblings = await FetchSiblingsAsync(client, entry.RepoId);
        }
        catch (Exception ex) when (ex is HttpRequestException or JsonException or OperationCanceledException)
        {
            // JsonException included: a malformed/unexpected Hub API response
            // shape for this one repo must not crash the whole catalog run.
            Console.Error.WriteLine($"    FAILED to list files for {entry.RepoId}: {ex.Message}");
            unresolved++;
            continue;
        }

        if (siblings is null || siblings.Count == 0)
        {
            Console.Error.WriteLine($"    no files listed for {entry.RepoId} -- repo may not exist, may be private, or the Hub API shape changed.");
            unresolved++;
            continue;
        }

        List<HfSibling> matches = siblings
            .Where(s => entry.Extensions.Any(ext => s.RFilename.EndsWith(ext, StringComparison.OrdinalIgnoreCase)))
            .Where(s => entry.Patterns is null || entry.Patterns.Any(p => s.RFilename.Contains(p, StringComparison.OrdinalIgnoreCase)))
            .OrderBy(s => s.RFilename, StringComparer.OrdinalIgnoreCase)
            .ToList();

        string patternsDisplay = entry.Patterns is null ? "(none)" : string.Join(",", entry.Patterns);

        if (matches.Count == 0)
        {
            Console.Error.WriteLine($"    no file matched extensions [{string.Join(",", entry.Extensions)}] pattern(s) [{patternsDisplay}] in {entry.RepoId} -- the repo's file layout may have changed since docs/prompts/p20261202-1707-download-models/claude-code-sonnet-5/20261202-download-models-script-gaps-report.md was written.");
            unresolved++;
            continue;
        }

        // A pattern meant to pin exactly one file (every entry except
        // moonshine-tiny-tflite's intentional multi-file bundle) that now
        // matches more than one is a sign the repo gained a new variant this
        // catalog doesn't account for -- refuse to guess which one to fetch
        // rather than silently downloading all of them (or an arbitrary one).
        if (!entry.ExpectMultiple && matches.Count > 1)
        {
            Console.Error.WriteLine($"    ambiguous: {matches.Count} files matched extensions [{string.Join(",", entry.Extensions)}] pattern(s) [{patternsDisplay}] in {entry.RepoId}, but this entry expects exactly one:");
            foreach (HfSibling m in matches)
            {
                Console.Error.WriteLine($"        {m.RFilename}");
            }
            Console.Error.WriteLine("    narrow this entry's pattern in the catalog -- refusing to guess which one to fetch.");
            unresolved++;
            continue;
        }

        if (o.DryRun)
        {
            foreach (HfSibling m in matches)
            {
                Console.WriteLine($"    would fetch: {m.RFilename}" + (m.Size is { } sz ? $"  ({FormatBytes(sz)})" : ""));
            }
            continue;
        }

        string[] repoParts = entry.RepoId.Split('/', 2);
        string repoDirName = repoParts.Length == 2 ? $"{repoParts[0]}__{repoParts[1]}" : entry.RepoId;
        string destDir = Path.Combine(d_models_root, entry.Bucket, repoDirName);
        string fullDestDir = Path.GetFullPath(destDir);

        foreach (HfSibling m in matches)
        {
            string relPath = m.RFilename.Replace('/', Path.DirectorySeparatorChar);
            string dest = Path.Combine(destDir, relPath);
            string fullDest = Path.GetFullPath(dest);

            // Hub-provided rfilename values are external input -- a repo
            // listing containing "../" segments must never be allowed to
            // write outside this entry's own model directory.
            if (fullDest != fullDestDir && !fullDest.StartsWith(fullDestDir + Path.DirectorySeparatorChar, StringComparison.Ordinal))
            {
                Console.Error.WriteLine($"    FAILED: '{m.RFilename}' resolves outside the model directory ({fullDest}) -- refusing to write it.");
                failed++;
                continue;
            }

            Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
            string etagSidecar = $"{dest}.etag";
            string resolveUrl = $"{hfResolveBase}/{entry.RepoId}/resolve/main/{EscapeHfPath(m.RFilename)}";

            (long? remoteLength, string? remoteEtag) = await TryGetRemoteMetaAsync(metaClient, resolveUrl);

            if (File.Exists(dest) && !o.Force)
            {
                bool etagMatches = remoteEtag is not null && File.Exists(etagSidecar)
                    && string.Equals(File.ReadAllText(etagSidecar).Trim(), remoteEtag, StringComparison.Ordinal);
                // Without an ETag to compare (header missing), size is the
                // best available signal, same as before -- but an ETag
                // mismatch always wins over a size coincidence: a same-size,
                // different-content update on the Hub must not be skipped.
                bool sizeOnlyMatches = remoteEtag is null && remoteLength is { } len0 && new FileInfo(dest).Length == len0;

                if (etagMatches || sizeOnlyMatches)
                {
                    if (o.Verbose)
                    {
                        Console.WriteLine($"    up-to-date ({(remoteLength is { } l ? FormatBytes(l) : "size unknown")}): {relPath}");
                    }
                    skipped++;
                    continue;
                }
            }

            // Deterministic (not GUID-suffixed) so an interrupted run leaves
            // at most one recognizable leftover per destination, and so a
            // later run can find and resume it instead of starting over.
            string tmp = $"{dest}.part";

            // Disk-space preflight: best-effort (remoteLength/the drive root
            // can be unavailable), so a failure here just skips the check
            // rather than blocking the file -- same fallback posture as the
            // ETag/length lookup above.
            if (remoteLength is { } needed)
            {
                try
                {
                    string? root = Path.GetPathRoot(fullDestDir);
                    long already = File.Exists(tmp) ? new FileInfo(tmp).Length : 0;
                    long stillNeeded = Math.Max(0, needed - already);
                    if (root is not null && new DriveInfo(root).AvailableFreeSpace < stillNeeded + 256L * 1024 * 1024)
                    {
                        Console.Error.WriteLine($"    FAILED: not enough free space on {root} for {relPath} (need ~{FormatBytes(stillNeeded)} more) -- skipping.");
                        failed++;
                        continue;
                    }
                }
                catch (IOException) { }
            }

            long resumeFrom = File.Exists(tmp) ? new FileInfo(tmp).Length : 0;
            // Only the hash-mismatch-after-a-complete-download case below
            // sets this: that means the bytes on disk are simply wrong, so
            // there is nothing worth resuming from. Every other failure path
            // (network error, exhausted retries, short transfer) leaves the
            // partial file in place for the next run to resume via Range.
            bool discardPartOnFailure = false;
            try
            {
                // A leftover partial that's already at (or somehow past)
                // the expected length -- e.g. the process died right after
                // the last write but before verification/promotion on a
                // prior run -- has nothing left to Range-fetch; asking for
                // "bytes=N-" when N == the full length gets a 416 from the
                // server. Skip straight to verifying what's already there.
                bool alreadyComplete = remoteLength is { } knownTotal0 && resumeFrom >= knownTotal0;
                long totalWritten;

                if (alreadyComplete)
                {
                    Console.WriteLine($"    {relPath}: existing partial file is already full length -- verifying instead of re-fetching.");
                    totalWritten = resumeFrom;
                }
                else
                {
                    Console.WriteLine($"    downloading: {relPath}" + (remoteLength is { } rl ? $"  ({FormatBytes(rl)})" : "") + (resumeFrom > 0 ? $"  [resuming from {FormatBytes(resumeFrom)}]" : ""));

                    using HttpRequestMessage req = new(HttpMethod.Get, resolveUrl);
                    if (resumeFrom > 0)
                    {
                        req.Headers.Range = new RangeHeaderValue(resumeFrom, null);
                    }

                    using HttpResponseMessage resp = await SendWithRetryAsync(client, req);
                    bool resumed = resumeFrom > 0 && resp.StatusCode == HttpStatusCode.PartialContent;
                    if (resumeFrom > 0 && !resumed)
                    {
                        // Server didn't honor the Range request (full 200
                        // OK, or any other outcome) -- restart this file
                        // from scratch rather than appending new bytes after
                        // a prefix that may not even belong to the same
                        // content anymore.
                        resumeFrom = 0;
                    }
                    resp.EnsureSuccessStatusCode();

                    using Stream s = await resp.Content.ReadAsStreamAsync();
                    using FileStream fs = new(tmp, resumed ? FileMode.Append : FileMode.Create, FileAccess.Write);
                    totalWritten = await CopyWithProgressAsync(s, fs, remoteLength, resumed ? resumeFrom : 0);
                }

                if (remoteLength is { } expected && totalWritten != expected)
                {
                    throw new IOException($"downloaded {totalWritten}/{expected} bytes -- keeping partial file to resume next run");
                }

                // The Hub's X-Linked-ETag for LFS-tracked files (true for
                // essentially every model weight on the Hub) IS the blob's
                // SHA-256 -- verify the fully-written file against it
                // whenever it looks like one. This catches same-length
                // corruption that the byte-count check above can't, whether
                // this file was resumed or downloaded in one shot.
                if (remoteEtag is { Length: 64 } candidateSha && candidateSha.All(Uri.IsHexDigit))
                {
                    string actualSha = await ComputeSha256Async(tmp);
                    if (!string.Equals(actualSha, candidateSha, StringComparison.OrdinalIgnoreCase))
                    {
                        discardPartOnFailure = true;
                        throw new IOException($"SHA-256 mismatch after download (expected {candidateSha}, got {actualSha}) -- discarding, nothing was replaced");
                    }
                }

                // Never silently replace an existing file: back it up with a
                // timestamp first, matching this repo's own
                // ApplyOverlay()/CopyArtifact() convention, before the new
                // content is promoted into place.
                if (File.Exists(dest))
                {
                    string bak = $"{dest}.bak-{DateTime.Now:yyyyMMddHHmmss}";
                    File.Copy(dest, bak, true);
                    Console.WriteLine($"    backed up existing {Path.GetFileName(dest)} -> {Path.GetFileName(bak)}");
                }

                File.Move(tmp, dest, overwrite: true);
                File.WriteAllText(etagSidecar, remoteEtag ?? "");
                downloaded++;
            }
            catch (Exception ex) when (ex is HttpRequestException or IOException or OperationCanceledException or UnauthorizedAccessException)
            {
                Console.Error.WriteLine($"    FAILED downloading {relPath}: {ex.Message}");
                failed++;
            }
            finally
            {
                if (discardPartOnFailure && File.Exists(tmp))
                {
                    try { File.Delete(tmp); } catch (IOException) { }
                }
            }
        }
    }

    return (downloaded, skipped, unresolved, failed);
}

async Task<List<HfSibling>?> FetchSiblingsAsync(HttpClient client, string repoId)
{
    string url = $"{hfApiBase}/{repoId}";
    using HttpRequestMessage req = new(HttpMethod.Get, url);
    using HttpResponseMessage resp = await SendWithRetryAsync(client, req);
    if (!resp.IsSuccessStatusCode)
    {
        throw new HttpRequestException($"{(int)resp.StatusCode} {resp.StatusCode} from {url}");
    }
    string json = await resp.Content.ReadAsStringAsync();
    HfModelInfo? info = JsonSerializer.Deserialize(json, HfJsonContext.Default.HfModelInfo);
    return info?.Siblings;
}

// Retries 429/502/503/504 with bounded exponential backoff (honoring
// Retry-After when the Hub sends one), since the Hub does rate-limit and a
// single transient hiccup shouldn't fail an entire catalog entry. A fresh
// HttpRequestMessage is sent per attempt -- the original can only be sent
// once, so it's cloned for every retry after the first.
async Task<HttpResponseMessage> SendWithRetryAsync(HttpClient client, HttpRequestMessage req, int maxAttempts = 4)
{
    for (int attempt = 1; ; attempt++)
    {
        HttpRequestMessage attemptReq = attempt == 1 ? req : CloneRequest(req);
        HttpResponseMessage resp = await client.SendAsync(attemptReq, HttpCompletionOption.ResponseHeadersRead);

        bool retryable = resp.StatusCode is HttpStatusCode.TooManyRequests
            or HttpStatusCode.BadGateway
            or HttpStatusCode.ServiceUnavailable
            or HttpStatusCode.GatewayTimeout;

        if (!retryable || attempt >= maxAttempts)
        {
            return resp;
        }

        TimeSpan delay = resp.Headers.RetryAfter?.Delta ?? TimeSpan.FromSeconds(Math.Pow(2, attempt));
        Console.Error.WriteLine($"    {(int)resp.StatusCode} {resp.StatusCode} from {req.RequestUri} -- retrying in {delay.TotalSeconds:0}s (attempt {attempt}/{maxAttempts})");
        resp.Dispose();
        await Task.Delay(delay);
    }
}

HttpRequestMessage CloneRequest(HttpRequestMessage req)
{
    HttpRequestMessage clone = new(req.Method, req.RequestUri);
    foreach (KeyValuePair<string, IEnumerable<string>> h in req.Headers)
    {
        clone.Headers.TryAddWithoutValidation(h.Key, h.Value);
    }
    return clone;
}

async Task<string> ComputeSha256Async(string path)
{
    using SHA256 sha = SHA256.Create();
    using FileStream fs = new(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1024 * 1024, useAsync: true);
    byte[] hash = await sha.ComputeHashAsync(fs);
    return Convert.ToHexString(hash).ToLowerInvariant();
}

// Best-effort only: a HEAD against the resolve URL may fail for reasons
// unrelated to the file itself (rate limiting, a transient CDN hiccup) --
// in that case, fall through to a real download rather than treating the
// file as unresolved.
//
// metaClient must NOT auto-follow redirects here. The resolve/main endpoint
// 302s to a per-blob CDN URL, and confirmed live against this repo's own
// catalog: the CDN response's own ETag is an unrelated storage-layer
// identifier (HF's Xet backend's internal content hash), not the file's
// real content hash -- X-Linked-ETag/X-Linked-Size, which DO match the
// actual bytes (verified against a direct SHA-256 of a downloaded file),
// are only present on this first 302 hop and are lost the moment it's
// auto-followed.
async Task<(long? Length, string? ETag)> TryGetRemoteMetaAsync(HttpClient metaClient, string resolveUrl)
{
    try
    {
        using HttpRequestMessage req = new(HttpMethod.Head, resolveUrl);
        using HttpResponseMessage resp = await metaClient.SendAsync(req);

        if ((int)resp.StatusCode is >= 300 and < 400 && resp.Headers.Location is not null)
        {
            long? redirLength = resp.Headers.TryGetValues("X-Linked-Size", out IEnumerable<string>? sizeVals)
                && long.TryParse(sizeVals.FirstOrDefault(), out long sz)
                ? sz
                : null;
            string? redirEtag = resp.Headers.TryGetValues("X-Linked-ETag", out IEnumerable<string>? etagVals)
                ? etagVals.FirstOrDefault()?.Trim('"')
                : null;
            return (redirLength, redirEtag);
        }

        if (!resp.IsSuccessStatusCode)
        {
            return (null, null);
        }

        // No redirect -- a small/non-LFS file served directly from git
        // storage. Its own Content-Length/ETag are authoritative here since
        // there's no CDN hop to lose them across.
        long? length = resp.Content.Headers.ContentLength;
        string? etag = resp.Headers.ETag?.Tag?.Trim('"');
        return (length, etag);
    }
    catch (HttpRequestException)
    {
        return (null, null);
    }
}

// Reports progress every ~100MB, since CopyToAsync gives no visibility into
// a multi-gigabyte transfer, and returns the total byte count now on disk
// (startOffset + newly-read bytes) so the caller can verify it against the
// advertised Content-Length before promoting the temp file -- startOffset is
// the already-resumed prefix length on a Range-resumed download, 0 otherwise.
async Task<long> CopyWithProgressAsync(Stream source, Stream destination, long? totalLength, long startOffset = 0)
{
    byte[] buffer = new byte[1024 * 1024];
    long total = startOffset;
    long nextReportAt = (startOffset / (100L * 1024 * 1024) + 1) * 100L * 1024 * 1024;
    int read;
    while ((read = await source.ReadAsync(buffer, 0, buffer.Length)) > 0)
    {
        await destination.WriteAsync(buffer, 0, read);
        total += read;
        if (total >= nextReportAt)
        {
            Console.WriteLine($"        ... {FormatBytes(total)}" + (totalLength is { } t ? $" / {FormatBytes(t)}" : ""));
            nextReportAt += 100L * 1024 * 1024;
        }
    }
    await destination.FlushAsync();
    return total;
}

string EscapeHfPath(string rfilename) =>
    string.Join('/', rfilename.Split('/').Select(Uri.EscapeDataString));

string FormatBytes(long bytes)
{
    string[] units = { "B", "KB", "MB", "GB", "TB" };
    double value = bytes;
    int unit = 0;
    while (value >= 1024 && unit < units.Length - 1)
    {
        value /= 1024;
        unit++;
    }
    return $"{value:0.#} {units[unit]}";
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

void PrintCatalogTable(List<ModelEntry> entries)
{
    // Spectre's own console-width auto-detection is unreliable once stdout
    // is redirected/piped (common for a script like this, invoked from CI
    // or with output tee'd to a log) -- it can collapse the whole table to
    // a single ellipsis instead of wrapping. Pin a fixed width so output
    // stays readable either way.
    AnsiConsole.Profile.Width = 160;

    Table table = new Table().Border(TableBorder.Rounded).Width(160);
    table.AddColumn(new TableColumn("Id").NoWrap());
    table.AddColumn("Bucket");
    table.AddColumn(new TableColumn("Repo").NoWrap());
    table.AddColumn("Pattern");
    table.AddColumn("Large");
    table.AddColumn("Gated");

    foreach (ModelEntry e in entries)
    {
        string patterns = e.Patterns is null ? "-" : string.Join(", ", e.Patterns);
        table.AddRow(e.Id, e.Bucket, e.RepoId, patterns, e.Large ? "yes" : "", e.Gated ? "yes" : "");
    }

    AnsiConsole.Write(table);
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

Options ParseArgs(string[] rawArgs)
{
    HashSet<string>? modelFilter = null;
    HashSet<string>? formatFilter = null;
    bool includeLarge = false;
    string? token = Environment.GetEnvironmentVariable("HF_TOKEN");
    bool list = false;
    bool dryRun = false;
    bool force = false;
    bool verbose = false;

    void RequireValue(string flag, int i)
    {
        if (i + 1 >= rawArgs.Length)
        {
            Console.Error.WriteLine($"ERROR: {flag} requires a value");
            PrintHelp();
            Environment.Exit(1);
        }
    }

    for (int i = 0; i < rawArgs.Length; i++)
    {
        switch (rawArgs[i])
        {
            case "--model":
                RequireValue("--model", i);
                modelFilter = rawArgs[++i].Split(',').ToHashSet(StringComparer.OrdinalIgnoreCase);
                break;
            case "--format":
                RequireValue("--format", i);
                formatFilter = rawArgs[++i].Split(',').ToHashSet(StringComparer.OrdinalIgnoreCase);
                break;
            case "--include-large":
                includeLarge = true;
                break;
            case "--token":
                RequireValue("--token", i);
                token = rawArgs[++i];
                Console.Error.WriteLine("    note: prefer the HF_TOKEN environment variable over --token -- a CLI value can leak via shell history or process listings.");
                break;
            case "--list":
                list = true;
                break;
            case "--dry-run":
                dryRun = true;
                break;
            case "--force":
                force = true;
                break;
            case "-v":
            case "--verbose":
                verbose = true;
                break;
            case "-h":
            case "--help":
                PrintHelp();
                Environment.Exit(0);
                break;
            default:
                Console.Error.WriteLine($"Unknown argument: {rawArgs[i]}");
                PrintHelp();
                Environment.Exit(1);
                break;
        }
    }

    return new Options(modelFilter, formatFilter, includeLarge, token, list, dryRun, force, verbose);
}

void PrintHelp()
{
    Console.WriteLine(
        """
        Usage: download-models.cs [options]

        Downloads test models for this repo's llama.cpp (GGUF), LiteRT (.tflite),
        and LiteRT-LM (.litertlm) backends from Hugging Face into
        externals/models/<bucket>/<owner>__<repo>/...

        See docs/prompts/p20261202-1707-download-models/claude-code-sonnet-5/20261202-download-models-script-gaps-report.md for the
        availability analysis behind the seed model table (--list shows it).

        Running with no arguments at all (like this) only prints this help --
        it never starts downloading. Pass at least one of the options below,
        even just --list or --dry-run, to actually do anything.

        --model <id|all>[,...]    Select specific model ids (default: every entry not
                                   marked "large"). --list shows every known id.
        --format <gguf|tflite|litertlm>[,...]
                                   Filter by target bucket (default: all)
        --include-large            Also include "large" entries (e.g. the ~35B
                                   Qwen3.6-35B-A3B-GGUF) when no --model filter is given
        --token <value>             Hugging Face access token (Bearer), for gated repos.
                                   Defaults to the HF_TOKEN environment variable.
        --list                     Print the full catalog and exit (even "large" entries), no
                                   network calls. An explicit --model/--format still narrows it.
        --dry-run                  Resolve each entry's real filename(s) via the Hub API and
                                   print them, without downloading anything
        --force                    Re-download even if an up-to-date local file already exists.
                                   Interrupted downloads resume automatically on the next run
                                   regardless of --force (matched against the Hub's content hash).
        -v, --verbose               Echo extra detail (per-entry notes, up-to-date skips)
        -h, --help                  Show this help
        """
    );
}

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------

// externals/models is a path relative to the current directory, same as
// every other folder this repo's own scripts (download-clone-native.cs,
// native-artifacts-deploy.cs) resolve against -- but unlike those, this one
// writes multi-gigabyte files, so landing them in the wrong place by running
// from outside the repo is expensive to notice and clean up. Fail loudly
// instead of silently creating externals/models/ somewhere unexpected.
void EnsureRunningFromRepoRoot()
{
    if (File.Exists("Directory.Build.props") && Directory.Exists(".git"))
    {
        return;
    }

    Console.Error.WriteLine("ERROR: this doesn't look like the repository root (no Directory.Build.props/.git in the current directory).");
    Console.Error.WriteLine($"    cwd: {Directory.GetCurrentDirectory()}");
    Console.Error.WriteLine("    run this script from the repo root so externals/models/ lands in the right place.");
    Environment.Exit(1);
}

void Initialize()
{
    folders.Add("System.IO.Directory.GetCurrentDirectory()", Directory.GetCurrentDirectory());
    folders.Add("System.Environment.CurrentDirectory", Environment.CurrentDirectory);

    Console.WriteLine(Figgle.Fonts.FiggleFonts.Standard.Render("moljac@HolisticWare"));
    Console.WriteLine(Figgle.Fonts.FiggleFonts.Standard.Render("downloading models..."));

    int max = folders.Keys.Max(k => k.Length);
    Console.WriteLine("folder_from_project_root".PadRight(max) + $" => {folder_from_project_root}");
    Console.WriteLine("filename".PadRight(max) + $" => {filename}");
    Console.WriteLine("app".PadRight(max) + $" => {app}");
    foreach (KeyValuePair<string, string> folder in folders)
    {
        Console.WriteLine($"{folder.Key.PadRight(max)} => {folder.Value}");
    }
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

record
                                        ModelEntry
                                        (
                                            string Id,
                                            string RepoId,
                                            string Bucket,
                                            string[] Extensions,
                                            string[]? Patterns,
                                            bool Gated,
                                            bool Large,
                                            string Note,
                                            bool ExpectMultiple = false
                                        );

record Options(
    HashSet<string>? ModelFilter,
    HashSet<string>? FormatFilter,
    bool IncludeLarge,
    string? Token,
    bool List,
    bool DryRun,
    bool Force,
    bool Verbose);

record HfSibling(
    [property: JsonPropertyName("rfilename")] string RFilename,
    [property: JsonPropertyName("size")] long? Size);

record HfModelInfo(
    [property: JsonPropertyName("siblings")] List<HfSibling>? Siblings);

[JsonSerializable(typeof(HfModelInfo))]
partial class HfJsonContext : JsonSerializerContext;
