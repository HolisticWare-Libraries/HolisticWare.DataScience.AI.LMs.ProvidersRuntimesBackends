using System.Collections.ObjectModel;
using TestUseCasesConsumers.LiteRTLM.v20261215;

namespace AppMAUI.LiteRTLM.Pages;

public partial class ChatPage : ContentPage
{
    private readonly ObservableCollection<ChatMessage> _messages = [];
    private List<(string Name, string Path)> _models = [];

    // See InitPage.xaml.cs's matching field/comment: sending a message here reaches the exact
    // same unresolved native symbol, so this page needs the same disable-not-just-warn treatment.
    private static readonly bool s_knownCrashingPlatform =
        DeviceInfo.Platform == DevicePlatform.iOS || DeviceInfo.Platform == DevicePlatform.MacCatalyst;

    public ChatPage()
    {
        InitializeComponent();
        ChatCollectionView.ItemsSource = _messages;
        _models = ModelDiscovery.FindLiteRtLmModels();
        ModelPicker.ItemsSource = _models.Select(m => m.Name).ToList();
        if (_models.Count > 0)
        {
            ModelPicker.SelectedIndex = 0;
        }

        if (s_knownCrashingPlatform)
        {
            SendButton.IsEnabled = false;
            PromptEntry.IsEnabled = false;
            PromptEntry.Placeholder = "Disabled: known native crash on this platform (see Init tab)";
        }
    }

    private async void OnSendClicked(object? sender, EventArgs e)
    {
        if (s_knownCrashingPlatform)
        {
            return;
        }

        string prompt = PromptEntry.Text ?? string.Empty;
        if (string.IsNullOrWhiteSpace(prompt))
        {
            return;
        }

        int selectedIndex = ModelPicker.SelectedIndex;
        if (selectedIndex < 0 || selectedIndex >= _models.Count)
        {
            AppendMessage("No model selected -- pick one above first.", isUser: false);
            return;
        }

        string modelPath = _models[selectedIndex].Path;
        AppendMessage(prompt, isUser: true);
        PromptEntry.Text = string.Empty;
        SendButton.IsEnabled = false;

        // Each turn reloads the model and generates against the prompt alone (no multi-turn
        // context is kept across sends) -- Model.RunOne's existing contract, same one-shot
        // pattern AppMAUI.LLamaCPP's ChatPage already uses. A real multi-turn session would need
        // a persistent LiteRtLmSession kept alive across sends, which is a larger change than
        // this page's scope. (See Header.Text in the .xaml: the page says "Prompt" and spells
        // this out, rather than calling itself a persistent chat -- independent review finding
        // "Chat Is Not Persistent or Multi-Turn".)
        //
        // [overlay fix, 2026-12-23] try/finally: Model.RunOne is awaited directly (no
        // ConsoleCapture wrapper here) -- an exception from it used to propagate straight out of
        // this async void handler, skipping SendButton.IsEnabled = true and leaving Send disabled
        // for the rest of the page's lifetime. Addresses the independent review's "Async UI
        // Exceptions and State Restoration" finding.
        try
        {
            (bool success, string message) = await Task.Run(() => Model.RunOne(modelPath, prompt));
            AppendMessage(success ? ExtractResponse(message) : message, isUser: false);
        }
        catch (Exception ex)
        {
            AppendMessage($"FAIL: unhandled exception: {ex}", isUser: false);
        }
        finally
        {
            SendButton.IsEnabled = true;
        }
    }

    private static string ExtractResponse(string message)
    {
        const string marker = "Response: ";
        int index = message.IndexOf(marker, StringComparison.Ordinal);
        return index < 0 ? message : message[(index + marker.Length)..];
    }

    private void AppendMessage(string text, bool isUser)
    {
        _messages.Add(new ChatMessage { Text = text, IsUser = isUser });
        ChatCollectionView.ScrollTo(_messages.Count - 1, position: ScrollToPosition.End, animate: true);
    }
}
