using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;

namespace TestUseCasesConsumers.LLamaCPP.v20261215;

/// <summary>
/// Text-to-speech via libmtmd (tools/mtmd/mtmd-helper.h's audio-generation pipeline), driven off
/// this project's own MtmdContext/MtmdGenAudio bindings -- not the llama-tts CLI, which this
/// repo's native build does not produce (see its own readme.md for why: LLAMA_BUILD_TOOLS stays
/// off; only the narrower LLAMA_BUILD_MTMD=ON library option was added).
/// Default model: Soprano-1.1-80M (ggml-org/Soprano-1.1-80M-GGUF) -- picked over Kokoro-82M
/// (also in this repo's catalog) because it takes a plain English prompt directly, with no
/// text-to-phoneme chat-template step that would require building llama.cpp's "common"/Jinja
/// library (deliberately out of scope here). See docs/multimodal/tts.md in the vendored
/// llama.cpp source for both models' documented parameters.
/// </summary>
public partial class
                                        Tts
{
    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        const string DefaultRelativeBackbonePath = "externals/models/gguf/ggml-org__Soprano-1.1-80M-GGUF/Soprano-1.1-80M-Q8_0.gguf";
        const string DefaultRelativeMmprojPath = "externals/models/gguf/ggml-org__Soprano-1.1-80M-GGUF/mmproj-Soprano-1.1-80M-F16.gguf";
        const string DefaultText = "Hello from llama dot cpp text to speech.";
        const string DefaultOutputPath = "tts-output.wav";

        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
        string backbonePath = args.Length > 0 ? args[0] : (repoRoot is null ? DefaultRelativeBackbonePath : Path.Combine(repoRoot, DefaultRelativeBackbonePath));
        string mmprojPath = args.Length > 1 ? args[1] : (repoRoot is null ? DefaultRelativeMmprojPath : Path.Combine(repoRoot, DefaultRelativeMmprojPath));
        string text = args.Length > 2 ? args[2] : DefaultText;
        string outputPath = args.Length > 3 ? args[3] : DefaultOutputPath;

        backbonePath = Path.GetFullPath(backbonePath);
        mmprojPath = Path.GetFullPath(mmprojPath);

        if (!File.Exists(backbonePath) || !File.Exists(mmprojPath))
        {
            Console.WriteLine("FAIL: model file(s) not found.");
            Console.WriteLine($"  backbone: {backbonePath} (exists: {File.Exists(backbonePath)})");
            Console.WriteLine($"  mmproj:   {mmprojPath} (exists: {File.Exists(mmprojPath)})");
            Console.WriteLine("Download with: dotnet run scripts/download-models.cs -- --model soprano-1.1-80m-gguf -v");
            Console.WriteLine("Usage: AppConsole.LLamaCPP --tts [backbonePath] [mmprojPath] [text] [outputPath]");
            return 1;
        }

        Console.WriteLine("LLamaCPP TTS test (libmtmd, balanced/CPU profile)");
        Console.WriteLine($"Backbone: {backbonePath}");
        Console.WriteLine($"Mmproj:   {mmprojPath}");
        Console.WriteLine($"Text:     {text}");
        Console.WriteLine();

        using LlamaModel model = LlamaModel.Load(backbonePath);
        using LlamaContext context = LlamaContext.Create(model, nCtx: 4096, nBatch: 512, nThreads: 4, embeddings: true);
        using MtmdContext mctx = MtmdContext.Load(mmprojPath, model);
        if (!mctx.SupportsAudioGeneration)
        {
            Console.WriteLine("FAIL: this mmproj does not support audio generation (MTMD_GEN_AUDIO_TYPE_NONE).");
            return 1;
        }

        Console.WriteLine($"Sample rate: {mctx.AudioSampleRate} Hz");
        using MtmdGenAudio gen = MtmdGenAudio.Create(context, mctx);
        using LlamaSamplerChain sampler = LlamaSamplerChain.CreateGreedy();
        byte[] wav = gen.GenerateWav(text, sampler, temp: 0.0f);
        File.WriteAllBytes(outputPath, wav);
        Console.WriteLine($"Wrote {wav.Length} bytes to {Path.GetFullPath(outputPath)}");

        // A real WAV file is at least a 44-byte RIFF/WAVE header; anything smaller means
        // generation produced no actual audio frames.
        return wav.Length > 44 ? 0 : 1;
    }
}
