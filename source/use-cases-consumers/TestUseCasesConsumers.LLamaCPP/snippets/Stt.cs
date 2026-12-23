using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;

namespace TestUseCasesConsumers.LLamaCPP.v20261215;

/// <summary>
/// Speech-to-text via libmtmd (tools/mtmd/mtmd.h's audio-*input* pipeline, a different code path
/// from Tts.cs's audio-generation one, but the same native library), driven off this project's
/// own MtmdContext/MtmdAsr bindings -- not llama-server's OpenAI-compatible /audio/transcriptions
/// endpoint, which this repo's native build does not produce (LLAMA_BUILD_SERVER stays off).
/// Default model: Qwen3-ASR-0.6B (ggml-org/Qwen3-ASR-0.6B-GGUF) -- the model llama.cpp's own
/// docs/multimodal.md lists as an ordinary chunk-based "Audio model". Its chat template is plain
/// ChatML role-tagging (no text-to-phoneme-style algorithm), so this snippet reproduces the exact
/// prompt format by hand instead of needing llama.cpp's "common"/Jinja library (see MtmdAsr.cs).
/// Default audio: this repo's own TTS snippet's output (see Tts.cs) -- a genuine closed-loop
/// round-trip test (synthesize known English text, then transcribe it back) rather than a
/// fabricated or unverifiable audio fixture.
///
/// KNOWN LIMITATION, not fixed here: loading ANY audio-input mmproj crashes this repo's .NET host
/// with a native heap-corruption abort ("malloc: *** error for object ...: pointer being freed
/// was not allocated"), always at the exact same point -- immediately after mtmd_init_from_file's
/// init_audio() prints its one-time "audio input is in experimental stage" warning -- before this
/// snippet's own code (MtmdAsr.Transcribe) ever runs. This is NOT specific to Qwen3-ASR's qwen3a
/// preprocessor: it reproduces identically for Ultravox-0.5-1B and Voxtral-Mini-3B too, both of
/// which use the unrelated, far more heavily exercised mtmd_audio_preprocessor_whisper (confirmed
/// by reading tools/mtmd/mtmd.cpp's init_audio() switch directly) -- ruling out a bug confined to
/// one model family.
///
/// CORRECTED CLAIM (per an independent Codex review of this finding, 2026-12-21 -- see
/// docs/prompts/.../openai-codex/gpt-6-luna/20261221-1027Z-claude-implementation-review.md F1):
/// an earlier version of this comment stated the pure-C++ isolation test (tmp/scripts/
/// MtmdCrashRepro/repro.cpp, which drives the exact same compiled libmtmd.dylib/mtmd_context_params
/// from a plain process with no .NET involved, and never crashes for any of the three models, even
/// under added heap stress up to 2 GB and up to 24 idle threads) proved this is "not a bug in this
/// binding's own code". That overstates the evidence. The C++ repro proves the native library does
/// not crash given these exact inputs from a non-.NET caller, and the independently hand-verified
/// NativeMtmdContextParams offset layout (byte-for-byte against tmp/scripts/MtmdAbiProbe/probe.cpp)
/// rules out a struct-layout/padding bug specifically. It does NOT exercise this binding's actual
/// interop boundary -- LibraryImport's SafeHandle marshalling of the llama_model*/mtmd_context*
/// pointers, or whatever native-library resolution/loading this repo's corehost apphost does
/// differently from a hand-linked C++ binary -- so it does not rule out an interop- or
/// host-loading-specific cause. (One concrete avenue checked and ruled out so far: this repo's
/// runtimes/osx-arm64/native folder -- and therefore every build output under samples/.../bin/ --
/// carries several stale, unused versioned copies of libllama/libggml-base alongside the live
/// ones, including one, libggml-base.1.0.0.dylib, that is not a real library at all but an
/// unresolved Git LFS pointer file with literal unresolved-merge-conflict markers baked into its
/// committed content. Neither this binding nor dyld's own @rpath resolution ever references that
/// exact filename -- every LC_LOAD_DYLIB in the actually-loaded libllama/libmtmd/libggml-base trio
/// agrees on one consistent version (1.3.0) by exact filename match -- and a bad dlopen of invalid
/// Mach-O content would fail cleanly at load time, not corrupt the heap after a successful warning
/// print deep inside init_audio(), so this stale/corrupt file is NOT the cause of this crash. It is
/// still real repo-hygiene debt worth cleaning up separately.) The crash reproduces in this repo's
/// .NET host in both Debug and Release builds, and with workstation GC + a reduced heap, so it
/// isn't specific to either of those either. Net effect: the honest, currently-supportable
/// conclusion is "does not reproduce in an isolated C++ control run against the same compiled
/// binaries; the exact .NET-specific trigger is unresolved" -- not "proven to be a native bug" and
/// not "proven not a binding bug". A real upstream PR, ggml-org/llama.cpp#23073 ("mtmd: add chunks
/// and fix preproc for qwen3a", release b9169), independently confirms a history of real bugs in
/// this area, including a "limit mtmd_chunk size (avoid blow up memory)" sub-commit, but since the
/// crash also hits the unrelated whisper preprocessor, that PR's qwen3a-only fix is unlikely to be
/// the whole story either way. This binding's plumbing (NativeApi.Mtmd.cs's mtmd_tokenize/
/// mtmd_helper_eval_chunks, MtmdAsr.cs) remains unexercised past this point as a result; its
/// native ABI was probe-verified the same careful way MtmdGenAudio's was, and it mirrors
/// tools/mtmd/mtmd-cli.cpp's own reference flow, but end-to-end transcription is UNCONFIRMED, not
/// validated -- do not treat MtmdAsr.Transcribe as tested until a managed run actually reaches it.
/// </summary>
public partial class
                                        Stt
{
    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        const string DefaultRelativeBackbonePath = "externals/models/gguf/ggml-org__Qwen3-ASR-0.6B-GGUF/Qwen3-ASR-0.6B-Q8_0.gguf";
        const string DefaultRelativeMmprojPath = "externals/models/gguf/ggml-org__Qwen3-ASR-0.6B-GGUF/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf";
        const string DefaultRelativeAudioPath = "tmp/scripts/MtmdAbiProbe/output/soprano-tts-output.wav";

        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
        string backbonePath = args.Length > 0 ? args[0] : (repoRoot is null ? DefaultRelativeBackbonePath : Path.Combine(repoRoot, DefaultRelativeBackbonePath));
        string mmprojPath = args.Length > 1 ? args[1] : (repoRoot is null ? DefaultRelativeMmprojPath : Path.Combine(repoRoot, DefaultRelativeMmprojPath));
        string audioPath = args.Length > 2 ? args[2] : (repoRoot is null ? DefaultRelativeAudioPath : Path.Combine(repoRoot, DefaultRelativeAudioPath));

        backbonePath = Path.GetFullPath(backbonePath);
        mmprojPath = Path.GetFullPath(mmprojPath);
        audioPath = Path.GetFullPath(audioPath);

        if (!File.Exists(backbonePath) || !File.Exists(mmprojPath))
        {
            Console.WriteLine("FAIL: model file(s) not found.");
            Console.WriteLine($"  backbone: {backbonePath} (exists: {File.Exists(backbonePath)})");
            Console.WriteLine($"  mmproj:   {mmprojPath} (exists: {File.Exists(mmprojPath)})");
            Console.WriteLine("Download with: dotnet run scripts/download-models.cs -- --model qwen3-asr-0.6b-gguf -v");
            Console.WriteLine("Usage: AppConsole.LLamaCPP --stt [backbonePath] [mmprojPath] [audioPath]");
            return 1;
        }

        if (!File.Exists(audioPath))
        {
            Console.WriteLine($"FAIL: audio file not found at '{audioPath}'.");
            Console.WriteLine("Generate one with: AppConsole.LLamaCPP --tts (writes tts-output.wav), then pass its path as the 3rd argument,");
            Console.WriteLine("or pass the path to any wav/mp3/flac file directly.");
            Console.WriteLine("Usage: AppConsole.LLamaCPP --stt [backbonePath] [mmprojPath] [audioPath]");
            return 1;
        }

        Console.WriteLine("LLamaCPP STT/ASR test (libmtmd, balanced/CPU profile)");
        Console.WriteLine($"Backbone: {backbonePath}");
        Console.WriteLine($"Mmproj:   {mmprojPath}");
        Console.WriteLine($"Audio:    {audioPath}");
        Console.WriteLine();

        using LlamaModel model = LlamaModel.Load(backbonePath);
        using LlamaContext context = LlamaContext.Create(model, nCtx: 4096, nBatch: 512, nThreads: 4);
        using MtmdContext mctx = MtmdContext.Load(mmprojPath, model);
        if (!mctx.SupportsAudioInput)
        {
            Console.WriteLine("FAIL: this mmproj does not accept audio input.");
            return 1;
        }

        using LlamaSamplerChain sampler = LlamaSamplerChain.CreateGreedy();
        string transcript = MtmdAsr.Transcribe(context, mctx, model, audioPath, sampler);
        Console.WriteLine($"Transcript: {transcript}");

        return transcript.Trim().Length > 0 ? 0 : 1;
    }
}
