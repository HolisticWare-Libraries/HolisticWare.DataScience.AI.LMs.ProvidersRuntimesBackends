using TestUseCasesConsumers.LLamaCPP.v20261215;

namespace AppMAUI.LLamaCPP.Pages;

public partial class TtsSttPage : ContentPage
{
    public TtsSttPage()
    {
        InitializeComponent();

        TabsCarousel.ItemsSource = new List<string> { "TTS", "STT" };
        TabsCarousel.ItemTemplate = new TtsSttTabTemplateSelector
        {
            TtsTemplate = new DataTemplate(BuildTtsView),
            SttTemplate = new DataTemplate(BuildSttView),
        };
    }

    // Built in code-behind, not XAML: a CarouselView's DataTemplate items each get their own
    // namescope, so x:Name'd controls inside a XAML template aren't reachable as page fields --
    // building the tree directly here lets the Clicked handler below just close over the local
    // Entry/Label variables instead of fighting that.
    private View BuildTtsView()
    {
        Entry textEntry = new() { Text = "Hello from llama dot cpp text to speech.", Placeholder = "Text to synthesize" };
        Label statusLabel = new() { Text = "Idle", FontAttributes = FontAttributes.Bold };
        Label resultLabel = new() { FontSize = 12, TextColor = Colors.Gray };
        Button synthesizeButton = new() { Text = "Synthesize" };

        synthesizeButton.Clicked += async (_, _) =>
        {
            synthesizeButton.IsEnabled = false;
            statusLabel.Text = "Running...";
            statusLabel.TextColor = Colors.Gray;
            resultLabel.Text = string.Empty;

            // [overlay fix, 2026-12-23] try/finally so an exception (e.g. the DllNotFoundException
            // for mtmd an independent review hit live) cannot leave Synthesize disabled for the
            // rest of the page's lifetime -- same "Async UI Exceptions and State Restoration"
            // finding as the other pages' handlers.
            try
            {
                string text = string.IsNullOrWhiteSpace(textEntry.Text) ? "Hello from llama dot cpp text to speech." : textEntry.Text;
                string outputPath = Path.Combine(FileSystem.Current.CacheDirectory, "tts-output.wav");

                // [overlay fix, 2026-12-23] outputPath is a fixed name reused on every run -- if
                // Tts.RunTest fails or throws before writing a new file, the PASS check below used
                // to see a leftover file from a previous *successful* run and report PASS for a
                // run that actually failed (the independent review's "TTS stale-output false-PASS"
                // finding). Delete any previous output first so a failed run can only see "no
                // file", never someone else's old success.
                if (File.Exists(outputPath))
                {
                    File.Delete(outputPath);
                }

                string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
                string backbonePath = ResolveModelPath(repoRoot, "externals/models/gguf/ggml-org__Soprano-1.1-80M-GGUF/Soprano-1.1-80M-Q8_0.gguf");
                string mmprojPath = ResolveModelPath(repoRoot, "externals/models/gguf/ggml-org__Soprano-1.1-80M-GGUF/mmproj-Soprano-1.1-80M-F16.gguf");

                string[] args = [backbonePath, mmprojPath, text, outputPath];
                string log = await Task.Run(() => ConsoleCapture.Run(() => Tts.RunTest(args)));

                bool success = File.Exists(outputPath) && new FileInfo(outputPath).Length > 44;
                statusLabel.Text = success ? "PASS" : "FAIL";
                statusLabel.TextColor = success ? Colors.Green : Colors.Red;
                resultLabel.Text = success ? $"Saved to: {outputPath}" : log;
            }
            catch (Exception ex)
            {
                statusLabel.Text = "FAIL (exception)";
                statusLabel.TextColor = Colors.Red;
                resultLabel.Text = $"FAIL: unhandled exception: {ex}";
            }
            finally
            {
                synthesizeButton.IsEnabled = true;
            }
        };

        return new VerticalStackLayout
        {
            Padding = 12,
            Spacing = 12,
            Children =
            {
                new Label { Text = "Text-to-speech (Soprano-1.1-80M via libmtmd)", FontAttributes = FontAttributes.Bold },
                textEntry,
                synthesizeButton,
                statusLabel,
                resultLabel,
            },
        };
    }

    private static string ResolveModelPath(string? repoRoot, string relativePath) => Path.GetFullPath(repoRoot is null ? relativePath : Path.Combine(repoRoot, relativePath));

    // Deliberately not wired to Stt.cs: llama.cpp's STT path (libmtmd's Qwen3-ASR/Ultravox/
    // Voxtral) aborts the whole process with a native crash before any managed code runs,
    // confirmed across all 3 model families by an independent same-day review -- see
    // docs/prompts/p20261212-1658-sample-smoke-test-tts-demo/cloud-frontier/openai-codex/
    // gpt-6-luna/20261221-1027Z-claude-implementation-review.md. Wiring a button to that path
    // would crash this app, not just fail a smoke test.
    private View BuildSttView()
    {
        return new VerticalStackLayout
        {
            Padding = 12,
            Spacing = 12,
            Children =
            {
                new Label { Text = "Speech-to-text (STT / ASR)", FontAttributes = FontAttributes.Bold },
                new Label
                {
                    Text = "Blocked for now: llama.cpp's STT path aborts the whole process with a native " +
                        "crash before any managed code runs (confirmed across 3 model families -- Qwen3-ASR, " +
                        "Ultravox, Voxtral -- by an independent review on 2026-12-21). This tab is left " +
                        "disabled rather than wired to a button that would crash the app.",
                    TextColor = Colors.DarkOrange,
                },
            },
        };
    }
}
