using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;

namespace TestUseCasesConsumers.LLamaCPP.v20261215;

/// <summary>
/// Text-from-image extraction via libmtmd (tools/mtmd/mtmd.h's vision-*input* pipeline, a
/// different code path from Tts.cs's audio-generation one and from Stt.cs's audio-*input* one,
/// but the same native library), driven off this project's own MtmdContext/MtmdOcr bindings.
/// text-from-image-extraction task's Phase 4 (LLamaCPP, vision-LLM prompting): unlike Phases
/// 1-3 (LiteRT/ONNX/LiteRTLM, each against a model dedicated to OCR), llama.cpp's vision
/// ecosystem has no dedicated-OCR-model equivalent -- this snippet prompts a general-purpose
/// small VLM (SmolVLM-500M-Instruct, ggml-org/SmolVLM-500M-Instruct-GGUF) to transcribe the text
/// it sees, the same way a user would type a request to any vision-chat model.
///
/// Default image: AppConsole.LiteRTLM/ONNX's own known-ground-truth OCR fixture
/// (assets/ocr_test_text.png), reused here rather than inventing a new one.
///
/// KNOWN LIMITATION, not fixed here: loading this (or any) vision mmproj crashes this repo's
/// .NET host with the exact same native heap-corruption abort MtmdAsr.cs's audio-input path hits
/// ("malloc: *** error for object ...: pointer being freed was not allocated", confirmed via
/// lldb -- see Stt.cs's doc comment for the full audio-side evidence). This was tried anyway,
/// rather than assumed blocked by the same bug, because reading tools/mtmd/mtmd.cpp directly
/// showed init_vision() (reached here) has no code in common with init_audio() (where the audio
/// crash is) beyond the shared mtmd_context constructor -- a real, reasoned basis for hoping this
/// path would differ, not just optimism. It did not: the crash reproduces here too, confirming
/// this is a broader, modality-independent bug class, not an audio-specific one.
///
/// New evidence gathered this pass, both of which point the same direction as the STT
/// investigation's own addendum report (20261221-llamacpp-stt-mtmd-binding-report-addendum-dotnet-isolation.md):
/// (1) MtmdContext.SilenceLogging() (silences mtmd's own separate logger entirely, confirmed by
/// the verbose model/tensor-dump lines vanishing from this run's output) does NOT avoid the
/// crash -- ruling out the "a long log line's calloc+free path detects pre-existing corruption"
/// theory that report's evidence point 5 raised but never tested. (2) The same pure-C++ isolation
/// harness that never crashes for any of the three audio models (tmp/scripts/MtmdCrashRepro/
/// repro.cpp) also never crashes for this vision model+mmproj pair -- confirmed by a real run,
/// "mtmd_init_from_file SUCCEEDED -- no crash" -- extending that report's central finding ("the
/// identical compiled native code behaves differently purely based on which process is calling
/// it") to vision as well as audio. The honest conclusion for this file, same standard as
/// Stt.cs's: structurally complete (this repo's own build already exports every function needed;
/// mtmd_init_from_file DOES succeed and load the idefics3 projector correctly when run outside
/// this repo's .NET host), but unable to reach MtmdOcr.Recognize in this repo's current .NET
/// environment, for a reason that is clearly real, reproducible, and shared with the audio path,
/// but whose exact native/.NET-interop trigger remains unidentified after real investigation.
/// </summary>
public partial class
                                        Ocr
{
    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        const string DefaultRelativeBackbonePath = "externals/models/gguf/ggml-org__SmolVLM-500M-Instruct-GGUF/SmolVLM-500M-Instruct-Q8_0.gguf";
        const string DefaultRelativeMmprojPath = "externals/models/gguf/ggml-org__SmolVLM-500M-Instruct-GGUF/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf";
        const string DefaultRelativeImagePath = "assets/ocr_test_text.png";
        const string DefaultInstruction = "What text do you see in this image? Transcribe it exactly.";

        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
        string backbonePath = args.Length > 0 ? args[0] : (repoRoot is null ? DefaultRelativeBackbonePath : Path.Combine(repoRoot, DefaultRelativeBackbonePath));
        string mmprojPath = args.Length > 1 ? args[1] : (repoRoot is null ? DefaultRelativeMmprojPath : Path.Combine(repoRoot, DefaultRelativeMmprojPath));
        string imagePath = args.Length > 2 ? args[2] : Path.Combine(AppContext.BaseDirectory, DefaultRelativeImagePath);
        string instruction = args.Length > 3 ? args[3] : DefaultInstruction;

        backbonePath = Path.GetFullPath(backbonePath);
        mmprojPath = Path.GetFullPath(mmprojPath);
        imagePath = Path.GetFullPath(imagePath);

        if (!File.Exists(backbonePath) || !File.Exists(mmprojPath))
        {
            Console.WriteLine("FAIL: model file(s) not found.");
            Console.WriteLine($"  backbone: {backbonePath} (exists: {File.Exists(backbonePath)})");
            Console.WriteLine($"  mmproj:   {mmprojPath} (exists: {File.Exists(mmprojPath)})");
            Console.WriteLine("Download with: dotnet run scripts/download-models.cs -- --model smolvlm-500m-instruct-gguf -v");
            Console.WriteLine("Usage: AppConsole.LLamaCPP --ocr [backbonePath] [mmprojPath] [imagePath] [instruction]");
            return 1;
        }

        if (!File.Exists(imagePath))
        {
            Console.WriteLine($"FAIL: image file not found at '{imagePath}'.");
            Console.WriteLine("Usage: AppConsole.LLamaCPP --ocr [backbonePath] [mmprojPath] [imagePath] [instruction]");
            return 1;
        }

        Console.WriteLine("LLamaCPP OCR/vision-LLM test (libmtmd, balanced/CPU profile)");
        Console.WriteLine($"Backbone:    {backbonePath}");
        Console.WriteLine($"Mmproj:      {mmprojPath}");
        Console.WriteLine($"Image:       {imagePath}");
        Console.WriteLine($"Instruction: {instruction}");
        Console.WriteLine();

        using LlamaModel model = LlamaModel.Load(backbonePath);
        using LlamaContext context = LlamaContext.Create(model, nCtx: 4096, nBatch: 512, nThreads: 4);
        using MtmdContext mctx = MtmdContext.Load(mmprojPath, model);
        if (!mctx.SupportsVisionInput)
        {
            Console.WriteLine("FAIL: this mmproj does not accept image input.");
            return 1;
        }

        using LlamaSamplerChain sampler = LlamaSamplerChain.CreateGreedy();
        string recognized = MtmdOcr.Recognize(context, mctx, model, imagePath, instruction, sampler);
        Console.WriteLine($"Response: {recognized}");

        return recognized.Trim().Length > 0 ? 0 : 1;
    }
}
