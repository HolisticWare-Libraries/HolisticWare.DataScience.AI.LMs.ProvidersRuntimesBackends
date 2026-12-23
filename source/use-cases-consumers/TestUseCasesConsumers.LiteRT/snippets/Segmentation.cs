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
                                        Segmentation
{
    /*
    MediaPipe's 6-class "Selfie Multiclass" body-part segmenter (background/hair/body-skin/
    face-skin/clothes/others) -- a direct answer to "can body segments be detected?" using the
    same Create/Compile/TensorBuffer/Run pipeline as RunTensorInferenceTest, one step further:
    the output is a per-pixel mask, not a single class vector. See assets/README.md for the
    preprocessing recipe and the (metadata-extracted, not guessed) label order.
    */
    public static
        int
                                        RunTest
                                        (                                            
                                        )
    {
        const string DefaultRelativeModelPath = "externals/models/tflite/litert-community__MediaPipe-Selfie-Segmentation/selfie_multiclass.tflite";
        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
        string modelPath = Path.GetFullPath(repoRoot is null ? DefaultRelativeModelPath : Path.Combine(repoRoot, DefaultRelativeModelPath));
        string imagePath = Path.Combine(AppContext.BaseDirectory, "assets", "selfie_test_img.png");
        string[] labels = ["background", "hair", "body-skin", "face-skin", "clothes", "others"];

        if (!File.Exists(modelPath))
        {
            // Non-fatal: this model is an optional extra download (not bundled like the
            // MobileNet-v2 classifier above), so its absence isn't a failure of this sample --
            // just an unrun test. Exit 0 so a default `dotnet run` with no extra downloads still
            // reports overall success.
            Console.WriteLine($"SKIP: segmentation model not found at '{modelPath}'.");
            Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model selfie-multiclass-tflite");
            return 0;
        }

        if (!File.Exists(imagePath))
        {
            // Unlike the model above, this is a bundled repo asset (assets/selfie_test_img.png,
            // copied to the output directory by the csproj) -- its absence means something is
            // actually broken, not just "optional extra not downloaded," so this stays a FAIL.
            Console.WriteLine($"FAIL: image file not found at '{imagePath}'.");
            return 1;
        }

        Console.WriteLine("LiteRT segmentation test (balanced/CPU profile)");
        Console.WriteLine($"Model: {modelPath}");
        Console.WriteLine($"Image: {imagePath}");
        Console.WriteLine();

        using LiteRtEnvironment environment = LiteRtEnvironment.Create();
        using LiteRtModel model = environment.LoadModelFromFile(modelPath);

        LiteRtSignatureInfo signatureInfo = model.GetSignatureInfo(0);
        Console.WriteLine($"Signature: '{signatureInfo.Key}' ({signatureInfo.InputNames.Count} input(s), {signatureInfo.OutputNames.Count} output(s))");

        LiteRtTensorShape inputShape = model.GetSignatureInputTensorShape(0, 0);
        LiteRtTensorShape outputShape = model.GetSignatureOutputTensorShape(0, 0);
        Console.WriteLine($"Input  '{inputShape.Name}': {inputShape.ElementType}, shape [{string.Join(", ", inputShape.Dimensions)}]");
        Console.WriteLine($"Output '{outputShape.Name}': {outputShape.ElementType}, shape [{string.Join(", ", outputShape.Dimensions)}]");

        using LiteRtCompiledModel compiledModel = LiteRtCompiledModel.Create(environment, model);

        int inputBufferSize = checked((int)compiledModel.GetInputBufferSize(0, 0));
        int outputBufferSize = checked((int)compiledModel.GetOutputBufferSize(0, 0));

        using LiteRtTensorBuffer inputBuffer = LiteRtTensorBuffer.CreateHostMemory(environment, inputShape.ElementType, inputShape.Dimensions, (nuint)inputBufferSize);
        using LiteRtTensorBuffer outputBuffer = LiteRtTensorBuffer.CreateHostMemory(environment, outputShape.ElementType, outputShape.Dimensions, (nuint)outputBufferSize);

        inputBuffer.Write(PreprocessSegmentationInput(imagePath, inputShape, inputBufferSize));

        compiledModel.Run(signatureIndex: 0, [inputBuffer], [outputBuffer]);

        byte[] outputBytes = new byte[outputBufferSize];
        outputBuffer.Read(outputBytes);

        string maskPath = Path.Combine(AppContext.BaseDirectory, "segmentation_output.png");
        DecodeAndSavenMask(outputShape, outputBytes, labels, maskPath);

        Console.WriteLine();
        Console.WriteLine("LiteRT segmentation test passed.");

        return 0;
    }

// This model's own documented input is a direct 256x256 resize (no aspect-ratio-preserving
// crop, unlike RunTensorInferenceTest's classifier above) scaled to [0, 1] with no mean/std
// normalization -- the preprocessing MediaPipe's Image Segmenter task shares across its
// bundled segmentation models.
    public static
        byte[]
                                        PreprocessSegmentationInput
                                        (
                                            string imagePath,
                                            LiteRtTensorShape inputShape,
                                            int bufferSizeBytes
                                        )
    {
        if (inputShape.ElementType != LiteRtElementType.Float32)
        {
            throw new NotSupportedException($"This preprocessing only supports Float32 input tensors; the model requires {inputShape.ElementType}.");
        }

        int[] dims = inputShape.Dimensions;
        bool isNchw = dims.Length == 4 && dims[1] == 3;
        bool isNhwc = dims.Length == 4 && dims[3] == 3;
        if (!isNchw && !isNhwc)
        {
            throw new NotSupportedException($"This preprocessing only supports a 3-channel NCHW or NHWC input; the model's shape is [{string.Join(", ", dims)}].");
        }

        int height = isNchw ? dims[2] : dims[1];
        int width = isNchw ? dims[3] : dims[2];

        using SKBitmap source = SKBitmap.Decode(imagePath) ?? throw new InvalidOperationException($"Could not decode image: {imagePath}");
        using SKBitmap image = source.Resize(
            new SKImageInfo(width, height, source.ColorType, source.AlphaType),
            new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));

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
                SKColor pixel = image.GetPixel(x, y);
                float r = pixel.Red / 255f;
                float g = pixel.Green / 255f;
                float b = pixel.Blue / 255f;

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

    // Per-pixel argmax over the class-confidence channel (works whether the model emits raw
    // logits or already-softmaxed probabilities -- argmax position is unaffected by that
    // monotonic difference), rendered as a color-coded PNG plus a textual per-class pixel-count
    // breakdown. This is the concrete, inspectable answer to "can body segments be detected?".
    public static
        void
                                        DecodeAndSavenMask
                                        (
                                            LiteRtTensorShape outputShape,
                                            byte[] outputBytes,
                                            string[] labels,
                                            string outputPngPath
                                        )
    {
        if (outputShape.ElementType != LiteRtElementType.Float32)
        {
            throw new NotSupportedException($"This test only decodes Float32 segmentation output; the model produced {outputShape.ElementType}.");
        }

        int[] dims = outputShape.Dimensions;
        int numClasses = labels.Length;
        bool isNchw = dims.Length == 4 && dims[1] == numClasses;
        bool isNhwc = dims.Length == 4 && dims[3] == numClasses;
        if (!isNchw && !isNhwc)
        {
            throw new NotSupportedException($"Expected a {numClasses}-channel NCHW or NHWC output; the model's shape is [{string.Join(", ", dims)}].");
        }

        int height = isNchw ? dims[2] : dims[1];
        int width = isNchw ? dims[3] : dims[2];
        int planeSize = height * width;

        ReadOnlySpan<float> scores = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(outputBytes);

        SKColor[] palette =
        [
            new SKColor(32, 32, 32),    // background
            new SKColor(120, 63, 4),    // hair
            new SKColor(237, 201, 175), // body-skin
            new SKColor(255, 219, 172), // face-skin
            new SKColor(0, 102, 204),   // clothes
            new SKColor(128, 128, 128), // others
        ];

        long[] classPixelCounts = new long[numClasses];
        using SKBitmap mask = new(width, height, isOpaque: true);

        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int bestClass = 0;
                float bestScore = float.NegativeInfinity;
                for (int c = 0; c < numClasses; c++)
                {
                    int index = isNchw ? ((c * planeSize) + (y * width) + x) : ((((y * width) + x) * numClasses) + c);
                    float score = scores[index];
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestClass = c;
                    }
                }

                classPixelCounts[bestClass]++;
                mask.SetPixel(x, y, palette[bestClass]);
            }
        }

        using SKImage maskImage = SKImage.FromBitmap(mask);
        using SKData maskPng = maskImage.Encode(SKEncodedImageFormat.Png, 100);
        using (FileStream maskFile = File.Create(outputPngPath))
        {
            maskPng.SaveTo(maskFile);
        }

        long totalPixels = (long)height * width;
        Console.WriteLine($"Per-pixel class breakdown ({width}x{height} = {totalPixels} pixels):");
        for (int c = 0; c < numClasses; c++)
        {
            double percent = 100.0 * classPixelCounts[c] / totalPixels;
            Console.WriteLine($"  {labels[c],-12} {percent,6:F2}%");
        }

        Console.WriteLine($"Color-coded mask saved to: {outputPngPath}");
    }

}
