using TestUseCasesConsumers.LiteRT.v20261215;

namespace AppMAUI.LiteRT.Pages;

public partial class InitPage : ContentPage
{
    private List<(string Name, string Path)> _models = [];

    public InitPage()
    {
        InitializeComponent();
        RescanModels();
    }

    private void OnRescanClicked(object? sender, EventArgs e) => RescanModels();

    private void RescanModels()
    {
        _models = ModelDiscovery.FindTfliteModels();
        ModelPicker.ItemsSource = _models.Select(m => m.Name).ToList();
        StatusLabel.Text = $"{_models.Count} model(s) found";
        StatusLabel.TextColor = Colors.Gray;
    }

    private async void OnRunNoModelClicked(object? sender, EventArgs e)
    {
        SetButtonsEnabled(false);
        StatusLabel.Text = "Running...";
        StatusLabel.TextColor = Colors.Gray;

        string log = await Task.Run(() => ConsoleCapture.Run(() => Smoke.RunTest()));

        bool success = log.Contains("Tier-1 smoke test passed", StringComparison.Ordinal);
        StatusLabel.Text = success ? "PASS (no model)" : "FAIL (no model)";
        StatusLabel.TextColor = success ? Colors.Green : Colors.Red;
        OutputEditor.Text = log;
        SetButtonsEnabled(true);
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

        string modelPath = _models[selectedIndex].Path;
        string log = await Task.Run(() => ConsoleCapture.Run(() => Smoke.RunTest(modelPath)));

        // LiteRT's core API has no tokenizer/generation concept (see Smoke.cs's own doc comment)
        // -- RunTest(modelPath) is only a forward-pass graph-load-and-run check, never real text,
        // so "passed" here means exactly that, not a generated response.
        bool success = log.Contains("forward-pass smoke test passed", StringComparison.Ordinal);
        StatusLabel.Text = success ? "PASS (with model)" : "FAIL (with model)";
        StatusLabel.TextColor = success ? Colors.Green : Colors.Red;
        OutputEditor.Text = log;
        SetButtonsEnabled(true);
    }

    private void SetButtonsEnabled(bool enabled)
    {
        RunNoModelButton.IsEnabled = enabled;
        RunWithModelButton.IsEnabled = enabled;
    }
}
