using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace TestUseCasesConsumers.ONNX;

/*
Text detection + recognition via PP-OCRv6-small's ONNX export (PaddlePaddle/PP-OCRv6_small_det_onnx +
PaddlePaddle/PP-OCRv6_small_rec_onnx, both Apache-2.0), run through the official Microsoft.ML.OnnxRuntime
managed API -- this repo's first real use case for TestUseCasesConsumers.ONNX (previously just the
template stub Class1.cs).

Same two-stage pipeline and known, deliberate simplification as TestUseCasesConsumers.LiteRT's OcrText.cs
(PP-OCRv6-Small-LiteRT): axis-aligned detected boxes via a connected-component flood fill over DBNet's
probability map, not DB's official rotated minimum-area quadrilaterals (no OpenCV/pyclipper equivalent in
this .NET/SkiaSharp stack). See that file for the full citation list behind the preprocessing recipes
reused here (ImageNet mean/std for detection, (pixel/255-0.5)/0.5 for recognition -- confirmed directly
against PaddleOCR's own ppocr/data/imaug source, not guessed).

Two things differ from the LiteRT version, both confirmed empirically via tmp/scripts/InspectOnnx rather
than assumed:
  1. This ONNX export is fully dynamic-shaped (input dims reported as -1/-1 for H and W on both models,
     and the rec model's time-step dimension is also dynamic), unlike the LiteRT .tflite pair's fixed
     640x640 / 48x320 signatures. Detection still resizes into a fixed 640x640 letterboxed square here
     anyway (not because the model requires it, but to reuse the exact same, already-validated recipe as
     the LiteRT version); recognition does NOT need Phase 1's fixed-320-width zero-padding, since the
     model's own time-step output adapts to whatever width is fed in.
  2. This ONNX rec repo ships no standalone character-dictionary file of its own -- unlike the LiteRT
     repo's characters.json, its CTC vocabulary is embedded inline inside inference.yml's
     PostProcess.character_dict instead (confirmed via a direct fetch: this repo's inference.yml is
     ~150KB, versus <1KB for the det model's, because of this). Rather than parse YAML for it, this reuses
     the already-downloaded litert-community/PP-OCRv6-Small-LiteRT characters.json: that LiteRT repo's own
     HF metadata declares PaddlePaddle/PP-OCRv6_small_rec_safetensors as its base_model, the same
     safetensors lineage this ONNX export is converted from, and RunTest below confirms the rec model's
     actual output class count matches characters.json's length before trusting it, rather than assuming
     the two exports kept the same class ordering.
*/
public static class
                                        OcrText
{
    private const int DetSize = 640;
    private const float DetThreshold = 0.3f;
    private const float DetBoxScoreThreshold = 0.5f;
    private const int DetMinBoxPixels = 12;
    private const float DetUnclipRatio = 1.5f;
    private const int RecHeight = 48;
    private const int RecMaxWidth = 960;

    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
        string Resolve(string relative) => repoRoot is null ? relative : Path.Combine(repoRoot, relative);

        string detModelPath = Resolve("externals/models/onnx/PaddlePaddle__PP-OCRv6_small_det_onnx/inference.onnx");
        string recModelPath = Resolve("externals/models/onnx/PaddlePaddle__PP-OCRv6_small_rec_onnx/inference.onnx");
        // Cross-runtime reuse -- see this file's header comment and the ppocrv6-small-rec-onnx
        // catalog entry in scripts/download-models.cs for why.
        string charactersPath = Resolve("externals/models/tflite/litert-community__PP-OCRv6-Small-LiteRT/characters.json");
        string imagePath = args.Length > 0 ? Path.GetFullPath(args[0]) : Path.Combine(AppContext.BaseDirectory, "assets", "ocr_test_text.png");

        if (!File.Exists(detModelPath) || !File.Exists(recModelPath) || !File.Exists(charactersPath))
        {
            // Non-fatal, same convention as this project's sibling runtimes: these are optional
            // extra downloads, not bundled, so their absence isn't a failure of this sample.
            Console.WriteLine($"SKIP: OCR model files not found under '{Path.GetDirectoryName(detModelPath)}' / '{Path.GetDirectoryName(charactersPath)}'.");
            Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model ppocrv6-small-det-onnx,ppocrv6-small-rec-onnx,ppocrv6-small-ocr-tflite");
            return 0;
        }

        if (!File.Exists(imagePath))
        {
            Console.WriteLine($"FAIL: image file not found at '{imagePath}'.");
            return 1;
        }

        Console.WriteLine("ONNX Runtime OCR (text detection + recognition) test (CPU)");
        Console.WriteLine($"Det model: {detModelPath}");
        Console.WriteLine($"Rec model: {recModelPath}");
        Console.WriteLine($"Image: {imagePath}");
        Console.WriteLine();

        string[] vocabulary = JsonSerializer.Deserialize<string[]>(File.ReadAllText(charactersPath))
            ?? throw new InvalidOperationException($"Could not parse '{charactersPath}' as a JSON string array.");

        using InferenceSession detSession = new(detModelPath);
        using InferenceSession recSession = new(recModelPath);

        int recOutputClasses = recSession.OutputMetadata.Values.First().Dimensions[^1];
        if (recOutputClasses > 0 && recOutputClasses != vocabulary.Length)
        {
            Console.WriteLine($"FAIL: rec model's output has {recOutputClasses} classes but '{charactersPath}' has {vocabulary.Length} entries -- vocabulary mismatch, decoded text would be garbage.");
            return 1;
        }

        using SKBitmap source = SKBitmap.Decode(imagePath) ?? throw new InvalidOperationException($"Could not decode image: {imagePath}");

        List<(int X, int Y, int Width, int Height, float Score)> boxes = DetectBoxes(source, detSession);
        // Reading order: top-to-bottom, then left-to-right.
        boxes.Sort((a, b) => a.Y != b.Y ? a.Y.CompareTo(b.Y) : a.X.CompareTo(b.X));
        Console.WriteLine($"Detected {boxes.Count} text box(es).");

        foreach ((int x, int y, int width, int height, float score) in boxes)
        {
            string text = RecognizeBox(source, x, y, width, height, recSession, vocabulary);
            Console.WriteLine($"  [{x},{y} {width}x{height}] (score {score:F2}): \"{text}\"");
        }

        Console.WriteLine();
        Console.WriteLine("ONNX Runtime OCR test passed.");
        return 0;
    }

    private static
        List<(int X, int Y, int Width, int Height, float Score)>
                                        DetectBoxes
                                        (
                                            SKBitmap source,
                                            InferenceSession detSession
                                        )
    {
        float ratio = Math.Min((float)DetSize / source.Width, (float)DetSize / source.Height);
        int resizedWidth = Math.Max(1, (int)Math.Round(source.Width * ratio));
        int resizedHeight = Math.Max(1, (int)Math.Round(source.Height * ratio));

        using SKBitmap resized = source.Resize(
            new SKImageInfo(resizedWidth, resizedHeight, source.ColorType, source.AlphaType),
            new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));

        // Paste onto a black-cleared 640x640 canvas (letterbox), same as the LiteRT version.
        using SKBitmap canvas = new(DetSize, DetSize, resized.ColorType, resized.AlphaType);
        using (SKCanvas skCanvas = new(canvas))
        {
            skCanvas.Clear(SKColors.Black);
            skCanvas.DrawBitmap(resized, 0, 0, new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));
        }

        const float meanR = 0.485f, meanG = 0.456f, meanB = 0.406f;
        const float stdR = 0.229f, stdG = 0.224f, stdB = 0.225f;

        DenseTensor<float> input = new([1, 3, DetSize, DetSize]);
        for (int y = 0; y < DetSize; y++)
        {
            for (int x = 0; x < DetSize; x++)
            {
                SKColor pixel = canvas.GetPixel(x, y);
                input[0, 0, y, x] = (pixel.Red / 255f - meanR) / stdR;
                input[0, 1, y, x] = (pixel.Green / 255f - meanG) / stdG;
                input[0, 2, y, x] = (pixel.Blue / 255f - meanB) / stdB;
            }
        }

        string inputName = detSession.InputMetadata.Keys.First();
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = detSession.Run([NamedOnnxValue.CreateFromTensor(inputName, input)]);
        Tensor<float> probabilityMap = outputs.First().AsTensor<float>();

        // Output is [1, 1, H', W'] -- dynamic-shaped, so read the real dimensions rather than
        // assuming they equal DetSize (ConvTranspose's output can differ slightly from the
        // input's spatial size depending on padding/stride arithmetic).
        int mapHeight = probabilityMap.Dimensions[2];
        int mapWidth = probabilityMap.Dimensions[3];
        float[] map = probabilityMap.ToArray();

        return FindTextBoxes(map, mapWidth, mapHeight, ratio, source.Width, source.Height);
    }

    // Threshold -> stack-based 4-connected flood fill -> per-component axis-aligned bbox + mean
    // probability score -> filter by score/pixel-count -> approximate "unclip" expansion. Same
    // algorithm and same deliberate axis-aligned-not-rotated simplification as the LiteRT
    // version's FindTextBoxes; see that file for the full rationale.
    private static
        List<(int X, int Y, int Width, int Height, float Score)>
                                        FindTextBoxes
                                        (
                                            float[] map,
                                            int mapWidth,
                                            int mapHeight,
                                            float resizeRatio,
                                            int originalWidth,
                                            int originalHeight
                                        )
    {
        bool[] visited = new bool[mapWidth * mapHeight];
        List<(int X, int Y, int Width, int Height, float Score)> boxes = [];
        Stack<int> stack = new();

        for (int startIndex = 0; startIndex < map.Length; startIndex++)
        {
            if (visited[startIndex] || map[startIndex] < DetThreshold)
            {
                continue;
            }

            int minX = startIndex % mapWidth, maxX = minX, minY = startIndex / mapWidth, maxY = minY;
            long pixelCount = 0;
            double probabilitySum = 0;

            stack.Push(startIndex);
            visited[startIndex] = true;

            while (stack.Count > 0)
            {
                int index = stack.Pop();
                int x = index % mapWidth, y = index / mapWidth;

                pixelCount++;
                probabilitySum += map[index];
                minX = Math.Min(minX, x);
                maxX = Math.Max(maxX, x);
                minY = Math.Min(minY, y);
                maxY = Math.Max(maxY, y);

                TryPush(x - 1, y, mapWidth, mapHeight, map, visited, stack);
                TryPush(x + 1, y, mapWidth, mapHeight, map, visited, stack);
                TryPush(x, y - 1, mapWidth, mapHeight, map, visited, stack);
                TryPush(x, y + 1, mapWidth, mapHeight, map, visited, stack);
            }

            if (pixelCount < DetMinBoxPixels)
            {
                continue;
            }

            float score = (float)(probabilitySum / pixelCount);
            if (score < DetBoxScoreThreshold)
            {
                continue;
            }

            int boxWidth = maxX - minX + 1;
            int boxHeight = maxY - minY + 1;
            float area = boxWidth * boxHeight;
            float perimeter = 2 * (boxWidth + boxHeight);
            float unclipDistance = perimeter > 0 ? area * DetUnclipRatio / perimeter : 0;

            float expandedMinX = minX - unclipDistance, expandedMinY = minY - unclipDistance;
            float expandedMaxX = maxX + unclipDistance, expandedMaxY = maxY + unclipDistance;

            // Map back to original image coordinates (undo the letterbox resize ratio), clamped.
            int finalX = Math.Clamp((int)Math.Round(expandedMinX / resizeRatio), 0, originalWidth - 1);
            int finalY = Math.Clamp((int)Math.Round(expandedMinY / resizeRatio), 0, originalHeight - 1);
            int finalRight = Math.Clamp((int)Math.Round(expandedMaxX / resizeRatio), 0, originalWidth - 1);
            int finalBottom = Math.Clamp((int)Math.Round(expandedMaxY / resizeRatio), 0, originalHeight - 1);

            boxes.Add((finalX, finalY, Math.Max(1, finalRight - finalX + 1), Math.Max(1, finalBottom - finalY + 1), score));
        }

        return boxes;
    }

    private static
        void
                                        TryPush
                                        (
                                            int x,
                                            int y,
                                            int mapWidth,
                                            int mapHeight,
                                            float[] map,
                                            bool[] visited,
                                            Stack<int> stack
                                        )
    {
        if (x < 0 || x >= mapWidth || y < 0 || y >= mapHeight)
        {
            return;
        }

        int index = (y * mapWidth) + x;
        if (visited[index] || map[index] < DetThreshold)
        {
            return;
        }

        visited[index] = true;
        stack.Push(index);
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
                                            InferenceSession recSession,
                                            string[] vocabulary
                                        )
    {
        using SKBitmap cropped = new(boxWidth, boxHeight, source.ColorType, source.AlphaType);
        source.ExtractSubset(cropped, new SKRectI(boxX, boxY, boxX + boxWidth, boxY + boxHeight));

        int targetWidth = Math.Clamp((int)Math.Round(RecHeight * (boxWidth / (double)boxHeight)), 1, RecMaxWidth);
        using SKBitmap resized = cropped.Resize(
            new SKImageInfo(targetWidth, RecHeight, cropped.ColorType, cropped.AlphaType),
            new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));

        DenseTensor<float> input = new([1, 3, RecHeight, targetWidth]);
        for (int y = 0; y < RecHeight; y++)
        {
            for (int x = 0; x < targetWidth; x++)
            {
                SKColor pixel = resized.GetPixel(x, y);
                input[0, 0, y, x] = (pixel.Red / 255f - 0.5f) / 0.5f;
                input[0, 1, y, x] = (pixel.Green / 255f - 0.5f) / 0.5f;
                input[0, 2, y, x] = (pixel.Blue / 255f - 0.5f) / 0.5f;
            }
        }

        string inputName = recSession.InputMetadata.Keys.First();
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = recSession.Run([NamedOnnxValue.CreateFromTensor(inputName, input)]);
        Tensor<float> logits = outputs.First().AsTensor<float>();

        // Output is [1, T, numClasses] -- T is dynamic (tracks input width), unlike the LiteRT
        // version's fixed 40 timesteps, so it is read from the real tensor rather than assumed.
        int timeSteps = logits.Dimensions[1];
        int numClasses = logits.Dimensions[2];
        float[] flat = logits.ToArray();

        return CtcGreedyDecode(flat, timeSteps, numClasses, vocabulary);
    }

    // Per-timestep argmax, collapse consecutive repeats, drop the blank class (index 0) --
    // standard CTC greedy decoding, same as the LiteRT version's CtcGreedyDecode.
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
        System.Text.StringBuilder text = new();
        int previousClass = -1;

        for (int t = 0; t < timeSteps; t++)
        {
            ReadOnlySpan<float> row = logits.Slice(t * numClasses, numClasses);
            int bestClass = 0;
            float bestValue = row[0];
            for (int c = 1; c < numClasses; c++)
            {
                if (row[c] > bestValue)
                {
                    bestValue = row[c];
                    bestClass = c;
                }
            }

            if (bestClass != 0 && bestClass != previousClass && bestClass < vocabulary.Length)
            {
                text.Append(vocabulary[bestClass]);
            }

            previousClass = bestClass;
        }

        return text.ToString();
    }
}
