using TestUseCasesConsumers.LiteRTLM.v20261215;

namespace AppMAUI.LiteRTLM.Pages;

public partial class InitPage : ContentPage
{
    private List<(string Name, string Path)> _models = [];

    // Real .litertlm model loading on iOS/MacCatalyst reaches the same
    // unresolved tflite::profiling::MaybeCreateSignpostProfiler() symbol as
    // the sibling AppMAUI.LiteRT app -- a genuine native build gap (see
    // externals/native/overlays/LiteRT-LM/cmake/packages/tflite/tflite_shim.cmake's
    // 2026-12-22 fix comment), already fixed in source but not yet rebuilt
    // into a deployed binary for this backend (its native source tree isn't
    // fetched in this checkout). A warning label next to a clickable button
    // is not a safe mitigation for a process-fatal crash -- disable the
    // button outright on the affected platforms until a rebuilt binary is
    // deployed here and this is verified fixed (AppMAUI.LiteRT's sibling
    // native library got exactly this fix rebuilt and deployed on
    // 2026-12-22; this backend's native source tree was not present in this
    // checkout to rebuild the same way in the same pass).
    private static readonly bool s_knownCrashingPlatform =
        DeviceInfo.Platform == DevicePlatform.iOS || DeviceInfo.Platform == DevicePlatform.MacCatalyst;

    public InitPage()
    {
        InitializeComponent();
        if (s_knownCrashingPlatform)
        {
            RunWithModelButton.IsEnabled = false;
            RunWithModelButton.Text = "Run -- with model loading (disabled: known crash on this platform)";
        }

        RescanModels();
    }

    private void OnRescanClicked(object? sender, EventArgs e) => RescanModels();

    private void RescanModels()
    {
        _models = ModelDiscovery.FindLiteRtLmModels();
        ModelPicker.ItemsSource = _models.Select(m => m.Name).ToList();
        StatusLabel.Text = $"{_models.Count} model(s) found";
        StatusLabel.TextColor = Colors.Gray;
    }

    // Unlike AppMAUI.LLamaCPP/AppMAUI.LiteRT, TestUseCasesConsumers.LiteRTLM has no Smoke.cs --
    // LiteRT-LM's native API has no model-free "is the runtime wired up at all" path the way
    // LiteRtEnvironment::Create() or llama_backend_init() do; the only entry point is
    // LiteRtLmEngine.Create(modelPath), which always needs a real model file. So this button is a
    // placeholder, not a second code path, and says so rather than silently doing nothing.
    private void OnRunNoModelClicked(object? sender, EventArgs e)
    {
        StatusLabel.Text = "N/A for this backend";
        StatusLabel.TextColor = Colors.DarkOrange;
        OutputEditor.Text = "TestUseCasesConsumers.LiteRTLM has no Smoke.cs: LiteRT-LM's native API only exposes " +
            "LiteRtLmEngine.Create(modelPath), which always requires a real model file. Use \"Run -- with model " +
            "loading\" below instead.";
    }

    private async void OnRunWithModelClicked(object? sender, EventArgs e)
    {
        int selectedIndex = ModelPicker.SelectedIndex;
        if (selectedIndex < 0 || selectedIndex >= _models.Count)
        {
            StatusLabel.Text = "No model selected";
            StatusLabel.TextColor = Colors.DarkOrange;
            OutputEditor.Text = "Pick a model from the list above first (tap \"Rescan models/\" if the list is empty).";
            return;
        }

        SetButtonsEnabled(false);
        StatusLabel.Text = "Running...";
        StatusLabel.TextColor = Colors.Gray;

        // [overlay fix, 2026-12-23] try/finally: unlike AppMAUI.LiteRT's Smoke.RunTest (wrapped
        // in ConsoleCapture.Run, which already catches exceptions), Model.RunOne is awaited
        // directly here -- an exception from it used to propagate straight out of this async void
        // handler, skipping SetButtonsEnabled(true) and leaving both buttons disabled for the
        // rest of the page's lifetime. Addresses the independent review's "Async UI Exceptions
        // and State Restoration" finding.
        try
        {
            string modelPath = _models[selectedIndex].Path;
            const string prompt = "What is the capital of France?";
            (bool success, string message) = await Task.Run(() => Model.RunOne(modelPath, prompt));

            StatusLabel.Text = success ? "PASS (with model)" : "FAIL (with model)";
            StatusLabel.TextColor = success ? Colors.Green : Colors.Red;
            OutputEditor.Text = $"Model: {modelPath}\nPrompt: {prompt}\n\n{message}";
        }
        catch (Exception ex)
        {
            StatusLabel.Text = "FAIL (exception)";
            StatusLabel.TextColor = Colors.Red;
            OutputEditor.Text = $"FAIL: unhandled exception: {ex}";
        }
        finally
        {
            SetButtonsEnabled(true);
        }
    }

    private void SetButtonsEnabled(bool enabled)
    {
        RunNoModelButton.IsEnabled = enabled;
        // Never re-enable the known-crashing button on an affected platform (it starts disabled
        // in the constructor for exactly that reason) -- this handler cannot normally run there
        // since a disabled button doesn't raise Clicked, but keep the invariant explicit rather
        // than relying on that alone.
        RunWithModelButton.IsEnabled = enabled && !s_knownCrashingPlatform;
    }
}
