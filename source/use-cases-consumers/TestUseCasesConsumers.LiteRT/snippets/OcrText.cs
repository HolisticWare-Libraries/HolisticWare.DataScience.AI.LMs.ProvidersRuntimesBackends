// Text-from-image extraction (OCR) for the plain LiteRT runtime, using
// litert-community/PP-OCRv6-Small-LiteRT (Apache-2.0, confirmed live on Hugging Face): a
// text-DETection model (DB/DBNet: ppocrv6_small_det_640_fp32.tflite, fixed 640x640 RGB input,
// single-channel 640x640 probability-map output) followed by a text-RECognition model
// (CTC: ppocrv6_small_rec_320_fp32.tflite, fixed 48-tall/320-wide RGB input, [40 timesteps x
// 18710 classes] output), decoded against the paired characters.json vocabulary (index 0 is
// the literal string "blank", the CTC blank class; real characters start at index 1).
//
// Preprocessing/postprocessing recipes below are the official PaddleOCR ones, not guessed:
// det uses ImageNet normalize (same mean/std as Image.cs's classification snippet), confirmed
// against ppocr/data/imaug/operators.py's NormalizeImage default and multiple secondary
// sources; rec uses (pixel/255 - 0.5)/0.5 (equivalently pixel/127.5 - 1.0), confirmed by
// reading ppocr/data/imaug/rec_img_aug.py's resize_norm_img directly from PaddlePaddle's own
// GitHub (Apache-2.0) on 2026-12-23.
//
// Deliberate simplification versus full PaddleOCR: this implements axis-aligned detected
// boxes (a connected-components + bounding-box pass over the thresholded probability map),
// not full DBPostProcess's rotated min-area quadrilaterals with pyclipper polygon unclipping
// -- there is no OpenCV/pyclipper-equivalent geometry library in this stack, and a from-scratch
// rotated-rect implementation was judged out of scope for a from-scratch sample snippet. The
// "unclip" expansion below approximates the official area/perimeter*unclip_ratio offset using
// each box's own width/height instead of a traced polygon's. This works well for roughly
// horizontal, non-rotated text (most printed/scanned documents and UI screenshots); curved or
// heavily rotated text will detect and recognize less reliably than upstream PaddleOCR.
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT.Native;
using SkiaSharp;

namespace TestUseCasesConsumers.LiteRT.v20261215;

public partial class
                                        OcrText
{
    private const int DetSize = 640;
    private const float DetThreshold = 0.3f;
    private const float DetBoxScoreThreshold = 0.5f;
    private const int DetMinBoxPixels = 12;
    private const float DetUnclipRatio = 1.5f;
    private const int RecHeight = 48;
    private const int RecMaxWidth = 320;

    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
        string Resolve(string relative) => repoRoot is null ? relative : Path.Combine(repoRoot, relative);

        string detModelPath = Resolve("externals/models/tflite/litert-community__PP-OCRv6-Small-LiteRT/ppocrv6_small_det_640_fp32.tflite");
        string recModelPath = Resolve("externals/models/tflite/litert-community__PP-OCRv6-Small-LiteRT/ppocrv6_small_rec_320_fp32.tflite");
        string charactersPath = Resolve("externals/models/tflite/litert-community__PP-OCRv6-Small-LiteRT/characters.json");
        string imagePath = args.Length > 0 ? Path.GetFullPath(args[0]) : Path.Combine(AppContext.BaseDirectory, "assets", "ocr_test_text.png");

        if (!File.Exists(detModelPath) || !File.Exists(recModelPath) || !File.Exists(charactersPath))
        {
            // Non-fatal, same convention as Segmentation.RunTest(): this model is an optional
            // extra download, not bundled, so its absence isn't a failure of this sample.
            Console.WriteLine($"SKIP: OCR model files not found under '{Path.GetDirectoryName(detModelPath)}'.");
            Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model ppocrv6-small-ocr-tflite");
            return 0;
        }

        if (!File.Exists(imagePath))
        {
            Console.WriteLine($"FAIL: image file not found at '{imagePath}'.");
            return 1;
        }

        Console.WriteLine("LiteRT OCR (text detection + recognition) test (balanced/CPU profile)");
        Console.WriteLine($"Image: {imagePath}");
        Console.WriteLine();

        string[] vocabulary = JsonSerializer.Deserialize<string[]>(File.ReadAllText(charactersPath))
            ?? throw new InvalidOperationException($"Could not parse '{charactersPath}' as a JSON string array.");

        using LiteRtEnvironment environment = LiteRtEnvironment.Create();
        using LiteRtModel detModel = environment.LoadModelFromFile(detModelPath);
        using LiteRtCompiledModel detCompiled = LiteRtCompiledModel.Create(environment, detModel);
        using LiteRtModel recModel = environment.LoadModelFromFile(recModelPath);
        using LiteRtCompiledModel recCompiled = LiteRtCompiledModel.Create(environment, recModel);

        using SKBitmap source = SKBitmap.Decode(imagePath) ?? throw new InvalidOperationException($"Could not decode image: {imagePath}");

        List<(int X, int Y, int Width, int Height, float Score)> boxes = DetectBoxes(source, environment, detCompiled);
        Console.WriteLine($"Detected {boxes.Count} text box(es).");

        foreach ((int x, int y, int width, int height, float score) in boxes)
        {
            string text = RecognizeBox(source, x, y, width, height, environment, recCompiled, vocabulary);
            Console.WriteLine($"  [{x},{y} {width}x{height}] (score {score:F2}): \"{text}\"");
        }

        Console.WriteLine();
        Console.WriteLine("LiteRT OCR test passed.");
        return 0;
    }

    private static
        List<(int X, int Y, int Width, int Height, float Score)>
                                        DetectBoxes
                                        (
                                            SKBitmap source,
                                            LiteRtEnvironment environment,
                                            LiteRtCompiledModel detCompiled
                                        )
    {
        float ratio = DetSize / (float)Math.Max(source.Width, source.Height);
        int resizedWidth = Math.Max(1, (int)Math.Round(source.Width * ratio));
        int resizedHeight = Math.Max(1, (int)Math.Round(source.Height * ratio));

        using SKBitmap resized = source.Resize(
            new SKImageInfo(resizedWidth, resizedHeight, source.ColorType, source.AlphaType),
            new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));

        using SKBitmap canvasBitmap = new(DetSize, DetSize, source.ColorType, source.AlphaType);
        using (SKCanvas canvas = new(canvasBitmap))
        {
            canvas.Clear(SKColors.Black);
            canvas.DrawBitmap(resized, 0, 0, new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));
        }

        const float meanR = 0.485f, meanG = 0.456f, meanB = 0.406f;
        const float stdR = 0.229f, stdG = 0.224f, stdB = 0.225f;

        int inputBufferSize = checked((int)detCompiled.GetInputBufferSize(0, 0));
        int outputBufferSize = checked((int)detCompiled.GetOutputBufferSize(0, 0));
        byte[] inputBuffer = new byte[inputBufferSize];
        Span<float> inputFloats = MemoryMarshal.Cast<byte, float>(inputBuffer.AsSpan());
        int planeSize = DetSize * DetSize;

        for (int y = 0; y < DetSize; y++)
        {
            for (int x = 0; x < DetSize; x++)
            {
                SKColor pixel = canvasBitmap.GetPixel(x, y);
                int index = (y * DetSize) + x;
                inputFloats[(0 * planeSize) + index] = (pixel.Red / 255f - meanR) / stdR;
                inputFloats[(1 * planeSize) + index] = (pixel.Green / 255f - meanG) / stdG;
                inputFloats[(2 * planeSize) + index] = (pixel.Blue / 255f - meanB) / stdB;
            }
        }

        using LiteRtTensorBuffer detInput = LiteRtTensorBuffer.CreateHostMemory(environment, LiteRtElementType.Float32, [1, 3, DetSize, DetSize], (nuint)inputBufferSize);
        using LiteRtTensorBuffer detOutput = LiteRtTensorBuffer.CreateHostMemory(environment, LiteRtElementType.Float32, [1, 1, DetSize, DetSize], (nuint)outputBufferSize);
        detInput.Write(inputBuffer);
        detCompiled.Run(signatureIndex: 0, [detInput], [detOutput]);

        byte[] outputBytes = new byte[outputBufferSize];
        detOutput.Read(outputBytes);
        ReadOnlySpan<float> probabilityMap = MemoryMarshal.Cast<byte, float>(outputBytes);

        return FindTextBoxes(probabilityMap, DetSize, DetSize, ratio, source.Width, source.Height);
    }

    /*
    Thresholds the DB probability map, labels 4-connected components with an iterative
    (stack-based) flood fill, turns each component into an axis-aligned box, approximates the
    official unclip expansion using that box's own width/height, then maps coordinates back
    from the padded detSize x detSize canvas into the original image's pixel space.
    */
    private static
        List<(int X, int Y, int Width, int Height, float Score)>
                                        FindTextBoxes
                                        (
                                            ReadOnlySpan<float> probabilityMap,
                                            int width,
                                            int height,
                                            float resizeRatio,
                                            int originalWidth,
                                            int originalHeight
                                        )
    {
        int[] labels = new int[width * height];
        List<(int MinX, int MinY, int MaxX, int MaxY, long PixelCount, double ScoreSum)> components = new();
        Stack<(int X, int Y)> stack = new();

        for (int startY = 0; startY < height; startY++)
        {
            for (int startX = 0; startX < width; startX++)
            {
                int startIndex = (startY * width) + startX;
                if (labels[startIndex] != 0 || probabilityMap[startIndex] < DetThreshold)
                {
                    continue;
                }

                int componentId = components.Count + 1;
                int minX = startX, maxX = startX, minY = startY, maxY = startY;
                long pixelCount = 0;
                double scoreSum = 0.0;

                stack.Push((startX, startY));
                labels[startIndex] = componentId;

                while (stack.Count > 0)
                {
                    (int x, int y) = stack.Pop();
                    int index = (y * width) + x;
                    pixelCount++;
                    scoreSum += probabilityMap[index];
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;

                    if (x > 0 && labels[index - 1] == 0 && probabilityMap[index - 1] >= DetThreshold) { labels[index - 1] = componentId; stack.Push((x - 1, y)); }
                    if (x < width - 1 && labels[index + 1] == 0 && probabilityMap[index + 1] >= DetThreshold) { labels[index + 1] = componentId; stack.Push((x + 1, y)); }
                    if (y > 0 && labels[index - width] == 0 && probabilityMap[index - width] >= DetThreshold) { labels[index - width] = componentId; stack.Push((x, y - 1)); }
                    if (y < height - 1 && labels[index + width] == 0 && probabilityMap[index + width] >= DetThreshold) { labels[index + width] = componentId; stack.Push((x, y + 1)); }
                }

                components.Add((minX, minY, maxX, maxY, pixelCount, scoreSum));
            }
        }

        List<(int X, int Y, int Width, int Height, float Score)> boxes = new();
        foreach ((int minX, int minY, int maxX, int maxY, long pixelCount, double scoreSum) in components)
        {
            if (pixelCount < DetMinBoxPixels)
            {
                continue;
            }

            float score = (float)(scoreSum / pixelCount);
            if (score < DetBoxScoreThreshold)
            {
                continue;
            }

            int boxWidth = maxX - minX + 1;
            int boxHeight = maxY - minY + 1;
            float area = boxWidth * boxHeight;
            float perimeter = 2f * (boxWidth + boxHeight);
            float unclipDistance = perimeter > 0 ? area * DetUnclipRatio / perimeter : 0f;

            float expandedMinX = minX - unclipDistance;
            float expandedMinY = minY - unclipDistance;
            float expandedMaxX = maxX + unclipDistance;
            float expandedMaxY = maxY + unclipDistance;

            // Map from the padded detSize x detSize canvas back to the original image.
            int originalMinX = Math.Clamp((int)Math.Floor(expandedMinX / resizeRatio), 0, originalWidth - 1);
            int originalMinY = Math.Clamp((int)Math.Floor(expandedMinY / resizeRatio), 0, originalHeight - 1);
            int originalMaxX = Math.Clamp((int)Math.Ceiling(expandedMaxX / resizeRatio), 0, originalWidth - 1);
            int originalMaxY = Math.Clamp((int)Math.Ceiling(expandedMaxY / resizeRatio), 0, originalHeight - 1);

            if (originalMaxX <= originalMinX || originalMaxY <= originalMinY)
            {
                continue;
            }

            boxes.Add((originalMinX, originalMinY, originalMaxX - originalMinX + 1, originalMaxY - originalMinY + 1, score));
        }

        // Reading order: top-to-bottom, then left-to-right.
        boxes.Sort((a, b) => a.Y != b.Y ? a.Y.CompareTo(b.Y) : a.X.CompareTo(b.X));
        return boxes;
    }

    private static
        string
                                        RecognizeBox
                                        (
                                            SKBitmap source,
                                            int boxX,
                                            int boxY,
                                            int boxWidth,
                                            int boxHeight,
                                            LiteRtEnvironment environment,
                                            LiteRtCompiledModel recCompiled,
                                            string[] vocabulary
                                        )
    {
        using SKBitmap crop = new(boxWidth, boxHeight, source.ColorType, source.AlphaType);
        source.ExtractSubset(crop, new SKRectI(boxX, boxY, boxX + boxWidth, boxY + boxHeight));

        int resizedWidth = Math.Min(RecMaxWidth, Math.Max(1, (int)Math.Ceiling(RecHeight * (boxWidth / (double)boxHeight))));
        using SKBitmap resized = crop.Resize(
            new SKImageInfo(resizedWidth, RecHeight, crop.ColorType, crop.AlphaType),
            new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));

        int inputBufferSize = checked((int)recCompiled.GetInputBufferSize(0, 0));
        int outputBufferSize = checked((int)recCompiled.GetOutputBufferSize(0, 0));
        byte[] inputBuffer = new byte[inputBufferSize];
        Span<float> inputFloats = MemoryMarshal.Cast<byte, float>(inputBuffer.AsSpan());
        int planeSize = RecHeight * RecMaxWidth;

        // Zero-initialized buffer already matches the post-normalize zero padding PaddleOCR's
        // own resize_norm_img uses for columns beyond resizedWidth, so only the real columns
        // need to be written.
        for (int y = 0; y < RecHeight; y++)
        {
            for (int x = 0; x < resizedWidth; x++)
            {
                SKColor pixel = resized.GetPixel(x, y);
                int index = (y * RecMaxWidth) + x;
                inputFloats[(0 * planeSize) + index] = pixel.Red / 127.5f - 1.0f;
                inputFloats[(1 * planeSize) + index] = pixel.Green / 127.5f - 1.0f;
                inputFloats[(2 * planeSize) + index] = pixel.Blue / 127.5f - 1.0f;
            }
        }

        using LiteRtTensorBuffer recInput = LiteRtTensorBuffer.CreateHostMemory(environment, LiteRtElementType.Float32, [1, 3, RecHeight, RecMaxWidth], (nuint)inputBufferSize);
        using LiteRtTensorBuffer recOutput = LiteRtTensorBuffer.CreateHostMemory(environment, LiteRtElementType.Float32, [1, 40, vocabulary.Length], (nuint)outputBufferSize);
        recInput.Write(inputBuffer);
        recCompiled.Run(signatureIndex: 0, [recInput], [recOutput]);

        byte[] outputBytes = new byte[outputBufferSize];
        recOutput.Read(outputBytes);
        ReadOnlySpan<float> logits = MemoryMarshal.Cast<byte, float>(outputBytes);

        return CtcGreedyDecode(logits, timeSteps: 40, numClasses: vocabulary.Length, vocabulary);
    }

    /*
    Greedy CTC decode: argmax per timestep, then collapse consecutive repeats and drop the
    blank class (vocabulary index 0, confirmed directly from characters.json's own first
    entry, the literal string "blank") -- the standard CTC decode rule.
    */
    private static
        string
                                        CtcGreedyDecode
                                        (
                                            ReadOnlySpan<float> logits,
                                            int timeSteps,
                                            int numClasses,
                                            string[] vocabulary
                                        )
    {
        StringBuilder result = new();
        int previousClass = -1;

        for (int t = 0; t < timeSteps; t++)
        {
            ReadOnlySpan<float> step = logits.Slice(t * numClasses, numClasses);
            int bestClass = 0;
            float bestScore = step[0];
            for (int c = 1; c < numClasses; c++)
            {
                if (step[c] > bestScore)
                {
                    bestScore = step[c];
                    bestClass = c;
                }
            }

            if (bestClass != 0 && bestClass != previousClass)
            {
                result.Append(vocabulary[bestClass]);
            }

            previousClass = bestClass;
        }

        return result.ToString();
    }
}
