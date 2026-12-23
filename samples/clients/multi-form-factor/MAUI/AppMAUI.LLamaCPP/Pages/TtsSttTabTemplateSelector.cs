namespace AppMAUI.LLamaCPP.Pages;

public class TtsSttTabTemplateSelector : DataTemplateSelector
{
    public DataTemplate? TtsTemplate { get; set; }
    public DataTemplate? SttTemplate { get; set; }

    protected override DataTemplate OnSelectTemplate(object item, BindableObject container)
    {
        return item switch
        {
            "TTS" => TtsTemplate ?? throw new InvalidOperationException("TtsTemplate must be set."),
            "STT" => SttTemplate ?? throw new InvalidOperationException("SttTemplate must be set."),
            _ => throw new ArgumentOutOfRangeException(nameof(item), item, "Expected \"TTS\" or \"STT\"."),
        };
    }
}
