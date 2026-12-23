// Tier-1 fix from docs/prompts/p20261212-1658-sample-smoke-test-tts-demo/cloud-frontier/
// anthropic-claude-code/sonnet-5/20261220-tts-stt-asr-runtime-support-report.md: a real
// ASR (speech-to-text) path built entirely on top of this project's existing raw-tensor
// LiteRT binding (no new native code), against litert-community/whisper-tiny's exported
// "encode"/"decode" .tflite signatures. See Speech/MelSpectrogram.cs, Speech/WhisperAsr.cs
// and Speech/WhisperTokenizer.cs for the feature-extraction, model-driving, and
// tokenizer-decode pieces respectively -- each documents exactly which of its constants
// are confirmed (empirically or from the model's own card) versus a named, standard,
// publicly-documented convention.
using TestUseCasesConsumers.LiteRT.v20261215.Speech;

namespace TestUseCasesConsumers.LiteRT.v20261215;

public partial class
                                        SpeechRecognition
{
    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        const string DefaultRelativeModelPath = "externals/models/tflite/litert-community__whisper-tiny/whisper_tiny_30s_f32.tflite";
        const string DefaultRelativeVocabPath = "externals/models/tflite/openai__whisper-tiny/vocab.json";

        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);

        string modelPath = args.Length > 0
                                ? args[0]
                                : ResolveUnderRepoRoot(repoRoot, DefaultRelativeModelPath);

        string vocabPath = ResolveUnderRepoRoot(repoRoot, DefaultRelativeVocabPath);

        // The bundled default clip is copied to the output directory next to the exe
        // (see the csproj's <None CopyToOutputDirectory> item), so it resolves relative
        // to AppContext.BaseDirectory regardless of the working directory the app is
        // launched from -- same pattern TensorInference.cs uses for its default image.
        string audioPath = args.Length > 1
                                ? Path.GetFullPath(args[1])
                                : Path.Combine(AppContext.BaseDirectory, "assets", "audio_sample.wav");

        if (!File.Exists(modelPath))
        {
            Console.WriteLine($"FAIL: model file not found at '{modelPath}'.");
            Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model whisper-tiny-tflite");
            return 1;
        }

        if (!File.Exists(vocabPath))
        {
            Console.WriteLine($"FAIL: tokenizer vocab not found at '{vocabPath}'.");
            Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model whisper-tiny-tokenizer");
            return 1;
        }

        if (!File.Exists(audioPath))
        {
            Console.WriteLine($"FAIL: audio file not found at '{audioPath}'.");
            Console.WriteLine("Usage: AppConsole.LiteRT --asr [modelPath] [audioPath]");
            return 1;
        }

        Console.WriteLine("LiteRT speech recognition test (balanced/CPU profile, Whisper-tiny)");
        Console.WriteLine($"Model: {modelPath}");
        Console.WriteLine($"Audio: {audioPath}");
        Console.WriteLine();

        float[] samples = WavFile.ReadMono16kPcm16(audioPath);
        Console.WriteLine($"Loaded {samples.Length} samples ({samples.Length / (double)MelSpectrogram.SampleRate:F2}s @ {MelSpectrogram.SampleRate} Hz).");

        float[] logMel = MelSpectrogram.Compute(samples);
        Console.WriteLine($"Computed log-mel spectrogram: [{MelSpectrogram.NMels}, {MelSpectrogram.NFrames}].");

        int[] startTokens =
        [
            WhisperTokenizer.StartOfTranscriptTokenId,
            WhisperTokenizer.EnglishLanguageTokenId,
            WhisperTokenizer.TranscribeTaskTokenId,
            WhisperTokenizer.NoTimestampsTokenId,
        ];

        using WhisperAsr asr = WhisperAsr.Load(modelPath);
        List<int> generatedIds = asr.Transcribe(logMel, startTokens);

        Console.WriteLine($"Generated {generatedIds.Count} token(s) (stopped at <|endoftext|> or the 128-token window limit).");

        WhisperTokenizer tokenizer = WhisperTokenizer.Load(vocabPath);
        string transcript = tokenizer.Decode(generatedIds);

        Console.WriteLine();
        Console.WriteLine($"Transcript: \"{transcript}\"");
        Console.WriteLine();
        Console.WriteLine(generatedIds.Count > 0
            ? "LiteRT speech recognition test passed (pipeline ran end to end; transcript accuracy is not independently verified -- see the Tier-1 report)."
            : "FAIL: no tokens were generated before immediately hitting <|endoftext|>.");

        return generatedIds.Count > 0 ? 0 : 1;
    }

    public static
        int
                                        RunTestMoonshine
                                        (
                                            string[] args
                                        )
    {
        const string DefaultRelativeModelDir = "externals/models/tflite/UsefulSensors__moonshine/tflite/tiny/float";
        const string DefaultRelativeVocabPath = "externals/models/tflite/UsefulSensors__moonshine/ctranslate2/tiny/vocabulary.json";

        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);

        string modelDir = args.Length > 0
                                ? args[0]
                                : ResolveUnderRepoRoot(repoRoot, DefaultRelativeModelDir);

        string vocabPath = ResolveUnderRepoRoot(repoRoot, DefaultRelativeVocabPath);

        string audioPath = args.Length > 1
                                ? Path.GetFullPath(args[1])
                                : Path.Combine(AppContext.BaseDirectory, "assets", "audio_sample.wav");

        string preprocessorPath = Path.Combine(modelDir, "preprocessor.tfl");
        string encoderPath = Path.Combine(modelDir, "encoder.tfl");
        string decoderInitialPath = Path.Combine(modelDir, "decoder_initial.tfl");
        string decoderPath = Path.Combine(modelDir, "decoder.tfl");

        foreach (string path in new[] { preprocessorPath, encoderPath, decoderInitialPath, decoderPath })
        {
            if (!File.Exists(path))
            {
                Console.WriteLine($"FAIL: model file not found at '{path}'.");
                Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model moonshine-tiny-tflite");
                return 1;
            }
        }

        if (!File.Exists(vocabPath))
        {
            Console.WriteLine($"FAIL: tokenizer vocabulary not found at '{vocabPath}'.");
            Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model moonshine-tiny-tokenizer");
            return 1;
        }

        if (!File.Exists(audioPath))
        {
            Console.WriteLine($"FAIL: audio file not found at '{audioPath}'.");
            Console.WriteLine("Usage: AppConsole.LiteRT --asr-moonshine [modelDir] [audioPath]");
            return 1;
        }

        Console.WriteLine("LiteRT speech recognition test (balanced/CPU profile, Moonshine-tiny)");
        Console.WriteLine($"Model dir: {modelDir}");
        Console.WriteLine($"Audio: {audioPath}");
        Console.WriteLine();

        float[] samples = WavFile.ReadMono16kPcm16(audioPath);
        Console.WriteLine($"Loaded {samples.Length} samples ({samples.Length / 16000.0:F2}s @ 16000 Hz).");

        using MoonshineAsr asr = MoonshineAsr.Load(preprocessorPath, encoderPath, decoderInitialPath, decoderPath);
        List<int> generatedIds;
        try
        {
            generatedIds = asr.Transcribe(samples);
        }
        catch (NotSupportedException ex)
        {
            // See MoonshineAsr.Transcribe's header comment: a confirmed LiteRT
            // dynamic-shape limitation, not something this sample can work around.
            Console.WriteLine($"FAIL (known blocker, not a bug in this sample): {ex.Message}");
            return 1;
        }

        Console.WriteLine($"Generated {generatedIds.Count} token(s) (stopped at </s> or the audio-duration-based step cap).");

        MoonshineTokenizer tokenizer = MoonshineTokenizer.Load(vocabPath);
        string transcript = tokenizer.Decode(generatedIds);

        Console.WriteLine();
        Console.WriteLine($"Transcript: \"{transcript}\"");
        Console.WriteLine();
        Console.WriteLine(generatedIds.Count > 0
            ? "LiteRT speech recognition test passed (pipeline ran end to end; transcript accuracy is not independently verified -- see the Tier-1 moonshine addendum)."
            : "FAIL: no tokens were generated before immediately hitting </s>.");

        return generatedIds.Count > 0 ? 0 : 1;
    }

    private static
        string
                                        ResolveUnderRepoRoot
                                        (
                                            string? repoRoot,
                                            string relativePath
                                        )
                                        =>
                                        Path.GetFullPath(repoRoot is null ? relativePath : Path.Combine(repoRoot, relativePath));
}
