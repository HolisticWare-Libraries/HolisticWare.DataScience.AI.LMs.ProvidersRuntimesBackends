namespace AppMAUI.LLamaCPP.Pages;

public class ChatTemplateSelector : DataTemplateSelector
{
    public DataTemplate? UserTemplate { get; set; }
    public DataTemplate? AssistantTemplate { get; set; }

    protected override DataTemplate OnSelectTemplate(object item, BindableObject container)
    {
        bool isUser = item is ChatMessage message && message.IsUser;
        return (isUser ? UserTemplate : AssistantTemplate) ?? throw new InvalidOperationException("Both UserTemplate and AssistantTemplate must be set.");
    }
}
