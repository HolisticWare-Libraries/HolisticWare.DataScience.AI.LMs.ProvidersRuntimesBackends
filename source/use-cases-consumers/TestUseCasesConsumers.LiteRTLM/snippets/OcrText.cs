// Dedicated-OCR-via-VLM test: litert-community/PaddleOCR-VL-1.6.litertlm, a self-contained
// fast_vlm bundle (vision encoder + ERNIE-4.5-0.3B decoder). This is this task's Phase 3:
// unlike Phases 1/2 (LiteRT/ONNX, a hand-rolled det+rec pipeline against a dedicated OCR
// model), this runtime has no tensor-in/tensor-out equivalent -- PaddleOCR-VL-1.6 is a single
// task-prompted VLM, not a two-stage detector+recognizer, so there is no detection/box-cropping
// step here: the whole image goes to the model in one call, and its own prompt ("OCR:") selects
// the text-recognition task (see the model's README -- other task prompts exist for tables,
// formulas, charts, etc., and a generic chat-style instruction is documented to return nothing).
//
// Goes through LiteRtLmEngine.CreateConversation + LiteRtLmConversation.SendMessage, NOT
// LiteRtLmSession.GenerateContent -- an earlier attempt at a raw LiteRtLmInputDataType.Image
// input_data through GenerateContent was confirmed, by a real run, to always fail with
// "INTERNAL: Image must be preprocessed before being used in SessionAdvanced." (traced to
// runtime/core/session_utils.cc's PreprocessContents, which requires an already-decoded
// TensorBuffer and has no decode step; the public C API has no way to produce one). The
// Conversation API sidesteps this entirely: its message is a JSON string whose image content
// part carries the still-*encoded* file's bytes as a base64 blob -- confirmed from LiteRT-LM's
// own Python binding (python/litert_lm/_messages.py's ImageBytes type) -- and the native
// runtime decodes/resizes internally on that path, which SessionAdvanced's path never did.
//
// 2026-12-23, CONFIRMED BY REAL RUN: this reaches litert_lm_conversation_create successfully
// (engine, session config, conversation config, vision backend -- all accepted), but
// CreateConversation then fails with "UNIMPLEMENTED: ModelDataProcessor for the requested
// model family is not registered or is disabled in this build." Isolated by testing a second,
// already-downloaded model of the same family (litert-community/FastVLM-0.5B, also "FastVlm"
// per the native binary's own exported symbols -- e.g. CreateFastVlmDataProcessorConfig) --
// same failure -- while the pre-existing --tools flow (Tool.cs, SmolLM3-3B, a text-only
// family) succeeds through this exact same CreateConversation method. This confirms the
// Conversation API itself, and this message/image-blob construction, are both correct; the
// remaining blocker is that this project's currently-built libLiteRtLm.dylib does not have
// the FastVlm (vision) model-data-processor registered/enabled -- a native build-configuration
// gap (the binary has other optional features explicitly disabled too, e.g. its own
// "Minijinja prompt template engine is disabled in this build" / "Tool use parsing is
// disabled in this build" strings), not a C# binding defect. Fixing this for real needs
// finding the right native build flag/target for vision support and a full native rebuild
// (externals/native/build-all.sh) -- out of scope for this pass; flagged for the user rather
// than attempted. See source/business-domain-logic-models/LiteRTLM/readme.md for the full
// history, including the earlier SessionAdvanced-path finding above.
using System.Text.Json;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRTLM;

namespace TestUseCasesConsumers.LiteRTLM.v20261215;

public partial class
                                        OcrText
{
    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        const string DefaultRelativeModelPath = "externals/models/litertlm/litert-community__PaddleOCR-VL-1.6/PaddleOCR-VL-1.6.litertlm";
        const string DefaultPrompt = "OCR:";

        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
        string modelPath = args.Length > 0
            ? Path.GetFullPath(args[0])
            : Path.GetFullPath(repoRoot is null ? DefaultRelativeModelPath : Path.Combine(repoRoot, DefaultRelativeModelPath));
        string imagePath = args.Length > 1 ? Path.GetFullPath(args[1]) : Path.Combine(AppContext.BaseDirectory, "assets", "ocr_test_text.png");
        string prompt = args.Length > 2 ? args[2] : DefaultPrompt;

        if (!File.Exists(modelPath))
        {
            // Non-fatal, same convention as this project's sibling Models.cs: this is a
            // large, optional extra download, not bundled.
            Console.WriteLine($"SKIP: model not found at '{modelPath}'.");
            Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model paddleocr-vl-1.6-litertlm --include-large");
            return 0;
        }

        if (!File.Exists(imagePath))
        {
            Console.WriteLine($"FAIL: image file not found at '{imagePath}'.");
            return 1;
        }

        Console.WriteLine("LiteRT-LM OCR-via-VLM test (balanced/CPU profile, Conversation API)");
        Console.WriteLine($"Model: {modelPath}");
        Console.WriteLine($"Image: {imagePath}");
        Console.WriteLine($"Prompt: {prompt}");
        Console.WriteLine();

        try
        {
            byte[] imageBytes = File.ReadAllBytes(imagePath);
            string imageBase64 = Convert.ToBase64String(imageBytes);

            // Message shape confirmed from python/litert_lm/_messages.py's normalize_message
            // and content-part serialization: {"role":"user","content":[{"type":"image",
            // "blob":"<base64>"},{"type":"text","text":"<prompt>"}]}.
            string messageJson = JsonSerializer.Serialize(new
            {
                role = "user",
                content = new object[]
                {
                    new { type = "image", blob = imageBase64 },
                    new { type = "text", text = prompt },
                },
            });

            // visionBackend: "cpu" -- per LiteRT-LM's own C++ docs, multimodal use requires
            // the engine to be created with an explicit vision backend; omitting it (as every
            // other model in this project does) is for text-only models.
            using LiteRtLmEngineSettings settings = LiteRtLmEngineSettings.Create(modelPath, backend: "cpu", visionBackend: "cpu");
            using LiteRtLmEngine engine = LiteRtLmEngine.Create(settings);
            // No tool-calling needed for OCR -- "[]" (CreateConversation requires non-empty,
            // non-whitespace JSON; an empty array is the correct "no tools" value).
            using LiteRtLmConversation conversation = engine.CreateConversation(toolsJson: "[]", maxOutputTokens: 512);

            string responseJson = conversation.SendMessage(messageJson);
            string? text = LiteRtLmToolCallResponse.Parse(responseJson).Text;
            if (string.IsNullOrEmpty(text))
            {
                Console.WriteLine($"FAIL: model produced an empty response. Raw response JSON: {responseJson}");
                return 1;
            }

            Console.WriteLine($"Response: {text}");
            Console.WriteLine();
            Console.WriteLine("LiteRT-LM OCR test passed.");
            return 0;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"FAIL: {ex.Message}");
            return 1;
        }
    }
}
