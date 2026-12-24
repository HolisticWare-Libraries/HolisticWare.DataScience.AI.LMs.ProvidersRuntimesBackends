using TestUseCasesConsumers.LiteRT.v20261215;

namespace AppMAUI.LiteRT.Pages;

// p01.md's item 6 calls this tab "Object Detection" -- renamed to "Classification" here because
// no bounding-box/object-detection model or snippet exists anywhere in this repo (confirmed:
// TensorInference.cs runs MobileNet-v2, a whole-image classifier, not a detector). Building a
// tab around a model that doesn't exist would just be a second, UI-flavored FAIL; this still
// answers the same underlying question ("can images be analyzed?") with what the repo actually
// has. See docs/prompts/p20261220-1007-refactoring-use-cases-snippets/cloud-frontier/
// anthropic-claude-code/sonnet-5/r01.md's item 6 finding.
public partial class ImagesPage : ContentPage
{
    // TensorInference.RunTest/Segmentation.RunTest are console-app snippets: they resolve their
    // demo image/label files with a plain Path.Combine(AppContext.BaseDirectory, "assets", ...),
    // and Segmentation.RunTest() takes no path argument at all, so there is no way to point it
    // elsewhere. A None/CopyToOutputDirectory MSBuild item does not land files there on
    // MacCatalyst (confirmed empirically: it copies into Contents/Resources/, not
    // Contents/MonoBundle/, which is what AppContext.BaseDirectory actually resolves to) -- so
    // this copies the three MauiAsset-packaged files out of the app package into
    // AppContext.BaseDirectory/assets/ once, here, the first time this page is shown.
    private static readonly string[] BundledAssetNames = ["Welsh_Springer_Spaniel.jpg", "imagenet_labels.txt", "selfie_test_img.png", "ocr_test_text.png"];
    private readonly Task _assetsReadyTask;

    public ImagesPage()
    {
        InitializeComponent();

        _assetsReadyTask = EnsureBundledAssetsCopiedAsync();

        TabsCarousel.ItemsSource = new List<string> { "Classification", "Segmentation", "OCR" };
        TabsCarousel.ItemTemplate = new ImagesTabTemplateSelector
        {
            ClassificationTemplate = new DataTemplate(BuildClassificationView),
            SegmentationTemplate = new DataTemplate(BuildSegmentationView),
            OcrTemplate = new DataTemplate(BuildOcrView),
        };
    }

    private static async Task EnsureBundledAssetsCopiedAsync()
    {
        string assetsDirectory = Path.Combine(AppContext.BaseDirectory, "assets");
        Directory.CreateDirectory(assetsDirectory);

        foreach (string name in BundledAssetNames)
        {
            string destinationPath = Path.Combine(assetsDirectory, name);
            if (File.Exists(destinationPath))
            {
                continue;
            }

            using Stream source = await FileSystem.Current.OpenAppPackageFileAsync(name);
            using FileStream destination = File.Create(destinationPath);
            await source.CopyToAsync(destination);
        }
    }

    // Built in code-behind, not XAML: a CarouselView's DataTemplate items each get their own
    // namescope, so x:Name'd controls inside a XAML template aren't reachable as page fields --
    // building the tree directly here lets the Clicked handler below just close over the local
    // Image/Label variables instead of fighting that (mirrors AppMAUI.LLamaCPP's TtsSttPage).
    private View BuildClassificationView()
    {
        Microsoft.Maui.Controls.Image previewImage = new() { HeightRequest = 180, Aspect = Aspect.AspectFit };
        string bundledImagePath = Path.Combine(AppContext.BaseDirectory, "assets", "Welsh_Springer_Spaniel.jpg");

        // The copy to bundledImagePath may still be in flight (it runs once, from the
        // constructor) -- show the preview once it lands rather than racing it here.
        _ = _assetsReadyTask.ContinueWith(_ =>
        {
            if (File.Exists(bundledImagePath))
            {
                MainThread.BeginInvokeOnMainThread(() => previewImage.Source = ImageSource.FromFile(bundledImagePath));
            }
        }, TaskScheduler.Default);

        Label statusLabel = new() { Text = "Idle", FontAttributes = FontAttributes.Bold };
        Editor logEditor = new() { IsReadOnly = true, HeightRequest = 280, FontFamily = MonospaceFontFamily() };
        Button runButton = new() { Text = "Run Classification (MobileNet-v2)" };

        runButton.Clicked += async (_, _) =>
        {
            runButton.IsEnabled = false;
            statusLabel.Text = "Running...";
            statusLabel.TextColor = Colors.Gray;

            // [overlay fix, 2026-12-23] try/finally: an exception from _assetsReadyTask (e.g. a
            // bundled asset missing at package-build time) used to propagate straight out of this
            // async void handler, skipping every re-enable below and leaving the button disabled
            // for the rest of the page's lifetime (every later click re-awaits the same faulted
            // task and re-throws). Addresses the independent review's "Async UI Exceptions and
            // State Restoration" finding.
            try
            {
                await _assetsReadyTask;

                List<(string Name, string Path)> models = ModelDiscovery.FindTfliteModels();
                (string Name, string Path)? model = models.FirstOrDefault(m => m.Name.Contains("mobilenet", StringComparison.OrdinalIgnoreCase));
                if (model is null)
                {
                    statusLabel.Text = "No MobileNet-v2 model found";
                    statusLabel.TextColor = Colors.DarkOrange;
                    logEditor.Text = "Expected a MobileNet-v2 .tflite model under this app's models/ folder or the repo's externals/models/tflite/.\n" +
                        "Download with: dotnet run scripts/download-models.cs -- --model mobilenet-v2-tflite";
                    return;
                }

                string[] args = File.Exists(bundledImagePath) ? [model.Value.Path, bundledImagePath] : [model.Value.Path];
                string log = await Task.Run(() => ConsoleCapture.Run(() => TensorInference.RunTest(args)));

                bool success = log.Contains("tensor inference test passed", StringComparison.Ordinal);
                statusLabel.Text = success ? "PASS" : "FAIL";
                statusLabel.TextColor = success ? Colors.Green : Colors.Red;
                logEditor.Text = log;
            }
            catch (Exception ex)
            {
                statusLabel.Text = "FAIL (exception)";
                statusLabel.TextColor = Colors.Red;
                logEditor.Text = $"FAIL: unhandled exception: {ex}";
            }
            finally
            {
                runButton.IsEnabled = true;
            }
        };

        return new VerticalStackLayout
        {
            Padding = 12,
            Spacing = 12,
            Children = { previewImage, runButton, statusLabel, logEditor },
        };
    }

    private View BuildSegmentationView()
    {
        Label statusLabel = new() { Text = "Idle", FontAttributes = FontAttributes.Bold };
        Editor logEditor = new() { IsReadOnly = true, HeightRequest = 240, FontFamily = MonospaceFontFamily() };
        Microsoft.Maui.Controls.Image maskImage = new() { HeightRequest = 180, Aspect = Aspect.AspectFit, IsVisible = false };
        Button runButton = new() { Text = "Run Segmentation (MediaPipe Selfie Multiclass)" };

        runButton.Clicked += async (_, _) =>
        {
            runButton.IsEnabled = false;
            statusLabel.Text = "Running...";
            statusLabel.TextColor = Colors.Gray;
            maskImage.IsVisible = false;

            // [overlay fix, 2026-12-23] try/finally -- see the Classification handler above's
            // matching comment.
            try
            {
                await _assetsReadyTask;
                string log = await Task.Run(() => ConsoleCapture.Run(() => Segmentation.RunTest()));

                bool skipped = log.Contains("SKIP:", StringComparison.Ordinal);
                bool success = log.Contains("segmentation test passed", StringComparison.Ordinal);
                statusLabel.Text = skipped ? "SKIPPED (model not downloaded)" : success ? "PASS" : "FAIL";
                statusLabel.TextColor = skipped ? Colors.DarkOrange : success ? Colors.Green : Colors.Red;
                logEditor.Text = log;

                // Segmentation.RunTest() always writes to the same fixed path -- copy it to a
                // uniquely-named file each run so ImageSource.FromFile doesn't show a stale, cached
                // bitmap from a previous run under the same original file name.
                string maskPath = Path.Combine(AppContext.BaseDirectory, "segmentation_output.png");
                if (success && File.Exists(maskPath))
                {
                    string uniquePath = Path.Combine(FileSystem.Current.CacheDirectory, $"segmentation_output_{Guid.NewGuid():N}.png");
                    File.Copy(maskPath, uniquePath, overwrite: true);
                    maskImage.Source = ImageSource.FromFile(uniquePath);
                    maskImage.IsVisible = true;
                }
            }
            catch (Exception ex)
            {
                statusLabel.Text = "FAIL (exception)";
                statusLabel.TextColor = Colors.Red;
                logEditor.Text = $"FAIL: unhandled exception: {ex}";
            }
            finally
            {
                runButton.IsEnabled = true;
            }
        };

        return new VerticalStackLayout
        {
            Padding = 12,
            Spacing = 12,
            Children = { runButton, statusLabel, logEditor, maskImage },
        };
    }

    private View BuildOcrView()
    {
        Microsoft.Maui.Controls.Image previewImage = new() { HeightRequest = 120, Aspect = Aspect.AspectFit };
        string bundledImagePath = Path.Combine(AppContext.BaseDirectory, "assets", "ocr_test_text.png");

        _ = _assetsReadyTask.ContinueWith(_ =>
        {
            if (File.Exists(bundledImagePath))
            {
                MainThread.BeginInvokeOnMainThread(() => previewImage.Source = ImageSource.FromFile(bundledImagePath));
            }
        }, TaskScheduler.Default);

        Label statusLabel = new() { Text = "Idle", FontAttributes = FontAttributes.Bold };
        Editor logEditor = new() { IsReadOnly = true, HeightRequest = 240, FontFamily = MonospaceFontFamily() };
        Button runButton = new() { Text = "Run OCR (PP-OCRv6-Small det+rec)" };

        runButton.Clicked += async (_, _) =>
        {
            runButton.IsEnabled = false;
            statusLabel.Text = "Running...";
            statusLabel.TextColor = Colors.Gray;

            // [overlay fix, 2026-12-23] try/finally -- see the Classification handler above's
            // matching comment.
            try
            {
                await _assetsReadyTask;
                string log = await Task.Run(() => ConsoleCapture.Run(() => OcrText.RunTest([])));

                bool skipped = log.Contains("SKIP:", StringComparison.Ordinal);
                bool success = log.Contains("OCR test passed", StringComparison.Ordinal);
                statusLabel.Text = skipped ? "SKIPPED (model not downloaded)" : success ? "PASS" : "FAIL";
                statusLabel.TextColor = skipped ? Colors.DarkOrange : success ? Colors.Green : Colors.Red;
                logEditor.Text = log;
            }
            catch (Exception ex)
            {
                statusLabel.Text = "FAIL (exception)";
                statusLabel.TextColor = Colors.Red;
                logEditor.Text = $"FAIL: unhandled exception: {ex}";
            }
            finally
            {
                runButton.IsEnabled = true;
            }
        };

        return new VerticalStackLayout
        {
            Padding = 12,
            Spacing = 12,
            Children = { previewImage, runButton, statusLabel, logEditor },
        };
    }

    private static string MonospaceFontFamily() => DeviceInfo.Platform == DevicePlatform.iOS || DeviceInfo.Platform == DevicePlatform.MacCatalyst
        ? "Courier"
        : DeviceInfo.Platform == DevicePlatform.Android
            ? "monospace"
            : DeviceInfo.Platform == DevicePlatform.WinUI
                ? "Consolas"
                : "Courier";
}
