namespace AppMAUI.LiteRT.Pages;

public class ImagesTabTemplateSelector : DataTemplateSelector
{
    public DataTemplate? ClassificationTemplate { get; set; }
    public DataTemplate? SegmentationTemplate { get; set; }
    public DataTemplate? OcrTemplate { get; set; }

    protected override DataTemplate OnSelectTemplate(object item, BindableObject container)
    {
        return item switch
        {
            "Classification" => ClassificationTemplate ?? throw new InvalidOperationException("ClassificationTemplate must be set."),
            "Segmentation" => SegmentationTemplate ?? throw new InvalidOperationException("SegmentationTemplate must be set."),
            "OCR" => OcrTemplate ?? throw new InvalidOperationException("OcrTemplate must be set."),
            _ => throw new ArgumentOutOfRangeException(nameof(item), item, "Expected \"Classification\", \"Segmentation\" or \"OCR\"."),
        };
    }
}
