// This app binds the core LiteRT C API: a raw tensor-in/tensor-out TFLite interpreter with
// no tokenizer or text-generation concept. It can (and does, below) run real vision models
// -- image classification and per-pixel body-part segmentation -- but it architecturally
// cannot run a text prompt. For that, see the sibling AppConsole.LiteRTLM sample, which
// binds LiteRT-LM's separate litert_lm_* API against local .litertlm language models. See
// docs/reports/20261202-samples-console-model-prompt-gaps-report.md for why these are two
// different apps rather than one.
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT.Native;

using SkiaSharp;

namespace TestUseCasesConsumers.LiteRT.v20261215;

public partial class
                                        Image
{
    // Decodes a real photo into the model's expected input layout. The resize-shorter-side-to-232,
    // center-crop-224, /255, ImageNet-mean/std-normalize, NCHW recipe is copied from
    // mobilenet_v2.tflite's own model card reference preprocessing (see assets/README.md) -- this
    // model was converted from a PyTorch Vision checkpoint, not Keras, so Keras's +/-1 scaling would
    // have been the wrong recipe. Only supports Float32, 3-channel NCHW/NHWC inputs (this bundled
    // model's actual shape) -- it is deliberately specific to this one model/image pairing, not a
    // general-purpose image preprocessor.
    public static
        byte[]
                                        Preprocess
                                        (
                                            string imagePath,
                                            LiteRtTensorShape inputShape,
                                            int bufferSizeBytes
                                        )
    {
        if (inputShape.ElementType != LiteRtElementType.Float32)
        {
            throw new NotSupportedException($"This image preprocessing only supports Float32 input tensors; the model requires {inputShape.ElementType}.");
        }

        int[] dims = inputShape.Dimensions;
        bool isNchw = dims.Length == 4 && dims[1] == 3;
        bool isNhwc = dims.Length == 4 && dims[3] == 3;
        if (!isNchw && !isNhwc)
        {
            throw new NotSupportedException($"This image preprocessing only supports a 3-channel NCHW or NHWC input; the model's shape is [{string.Join(", ", dims)}].");
        }

        int height = isNchw ? dims[2] : dims[1];
        int width = isNchw ? dims[3] : dims[2];

        using SKBitmap source = SKBitmap.Decode(imagePath) ?? throw new InvalidOperationException($"Could not decode image: {imagePath}");

        const int resizeTarget = 232;
        int resizedWidth;
        int resizedHeight;
        if (source.Width < source.Height)
        {
            resizedWidth = resizeTarget;
            resizedHeight = (int)Math.Round(source.Height * (resizeTarget / (double)source.Width));
        }
        else
        {
            resizedHeight = resizeTarget;
            resizedWidth = (int)Math.Round(source.Width * (resizeTarget / (double)source.Height));
        }

        // SKFilterMode.Linear is the bilinear/triangle filter -- ImageSharp's "Triangle" named
        // the same kernel; SkiaSharp names it by what it does instead.
        using SKBitmap resized = source.Resize(
            new SKImageInfo(resizedWidth, resizedHeight, source.ColorType, source.AlphaType),
            new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));

        int cropX = (resizedWidth - width) / 2;
        int cropY = (resizedHeight - height) / 2;
        using SKBitmap cropped = new(width, height, resized.ColorType, resized.AlphaType);
        resized.ExtractSubset(cropped, new SKRectI(cropX, cropY, cropX + width, cropY + height));

        const float meanR = 0.485f, meanG = 0.456f, meanB = 0.406f;
        const float stdR = 0.229f, stdG = 0.224f, stdB = 0.225f;

        byte[] buffer = new byte[bufferSizeBytes];
        // .AsSpan() disambiguates to the Span<T>-returning Cast overload explicitly -- a bare
        // byte[] argument resolves to the ReadOnlySpan<T> overload instead under net10.0 (but
        // not net11.0), which this Span<float> assignment then fails to compile against.
        Span<float> floatBuffer = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(buffer.AsSpan());
        int planeSize = height * width;

        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                SKColor pixel = cropped.GetPixel(x, y);
                float r = (pixel.Red / 255f - meanR) / stdR;
                float g = (pixel.Green / 255f - meanG) / stdG;
                float b = (pixel.Blue / 255f - meanB) / stdB;

                if (isNchw)
                {
                    floatBuffer[(0 * planeSize) + (y * width) + x] = r;
                    floatBuffer[(1 * planeSize) + (y * width) + x] = g;
                    floatBuffer[(2 * planeSize) + (y * width) + x] = b;
                }
                else
                {
                    int baseIndex = ((y * width) + x) * 3;
                    floatBuffer[baseIndex + 0] = r;
                    floatBuffer[baseIndex + 1] = g;
                    floatBuffer[baseIndex + 2] = b;
                }
            }
        }

        return buffer;
    }
}