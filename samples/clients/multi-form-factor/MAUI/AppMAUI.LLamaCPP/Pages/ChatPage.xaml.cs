using System.Collections.ObjectModel;
using TestUseCasesConsumers.LLamaCPP.v20261215;

namespace AppMAUI.LLamaCPP.Pages;

public partial class ChatPage : ContentPage
{
    private readonly ObservableCollection<ChatMessage> _messages = [];
    private List<(string Name, string Path)> _models = [];

    public ChatPage()
    {
        InitializeComponent();
        ChatCollectionView.ItemsSource = _messages;
        _models = ModelDiscovery.FindGgufModels();
        ModelPicker.ItemsSource = _models.Select(m => m.Name).ToList();
        if (_models.Count > 0)
        {
            ModelPicker.SelectedIndex = 0;
        }
    }

    private async void OnSendClicked(object? sender, EventArgs e)
    {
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
        // pattern MainPage.xaml.cs's own Run button already uses. A real multi-turn session
        // would need a persistent LlamaContext kept alive across sends, which is a larger
        // change than this page's scope.
        (bool success, string message) = await Task.Run(() => Model.RunOne(modelPath, prompt));
        AppendMessage(success ? ExtractResponse(message) : message, isUser: false);
        SendButton.IsEnabled = true;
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
