using System.Runtime.InteropServices;
using System.Text;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT.Native;
using SkiaSharp;

namespace AppMAUI.LiteRT;

public partial class MainPage : ContentPage
{
	public MainPage()
	{
		InitializeComponent();
	}

	private async void OnRunClicked(object? sender, EventArgs e)
	{
		RunButton.IsEnabled = false;
		StatusLabel.Text = "Running...";
		StatusLabel.TextColor = Colors.Gray;
		OutputEditor.Text = string.Empty;

		try
		{
			// Asset extraction (FileSystem.OpenAppPackageFileAsync) needs the MAUI dispatcher
			// context, so it happens here before handing off to the background thread for the
			// native/inference work -- a plain file path is all the native API needs from that
			// point on. A missing/unreadable bundled asset is a packaging bug, not a user error,
			// but it must still be caught: this runs in an async void handler, so an uncaught
			// exception here would otherwise bubble up as an unhandled platform exception instead
			// of a clean FAIL, and RunButton would stay disabled forever.
			string classifyImagePath = await ExtractAssetAsync("litert/Welsh_Springer_Spaniel.jpg");
			string labelsPath = await ExtractAssetAsync("litert/imagenet_labels.txt");
			string classifyModelPath = await ExtractAssetAsync("litert/mobilenet_v2.tflite");
			string segmentImagePath = await ExtractAssetAsync("litert/selfie_test_img.png");
			string segmentModelPath = await ExtractAssetAsync("litert/selfie_multiclass.tflite");

			(bool success, string statusText, string log) = await Task.Run(() => RunSmokeTest(
				classifyModelPath, classifyImagePath, labelsPath, segmentModelPath, segmentImagePath));

			StatusLabel.Text = statusText;
			StatusLabel.TextColor = success ? Colors.Green : Colors.Red;
			OutputEditor.Text = log;
		}
		catch (Exception ex)
		{
			StatusLabel.Text = "FAIL";
			StatusLabel.TextColor = Colors.Red;
			OutputEditor.Text = $"FAIL: {ex.Message}";
		}
		finally
		{
			RunButton.IsEnabled = true;
		}
	}

	private static (bool Success, string StatusText, string Log) RunSmokeTest(
		string classifyModelPath, string classifyImagePath, string labelsPath,
		string segmentModelPath, string segmentImagePath)
	{
		StringBuilder log = new();

		if (!RunTier1(log))
		{
			return (false, "FAIL", log.ToString());
		}

		log.AppendLine();
		if (!RunClassificationTest(log, classifyModelPath, classifyImagePath, labelsPath))
		{
			return (false, "FAIL", log.ToString());
		}

		log.AppendLine();
		// Segmentation stays optional for the overall PASS/FAIL (classification is the test that
		// must succeed), but its own outcome must still be visible in the status label itself --
		// not just buried in a log a reader might not scroll to -- so a silently-skipped or
		// silently-broken segmentation test can never be mistaken for a full pass.
		bool segmentationPassed = RunSegmentationTest(log, segmentModelPath, segmentImagePath);
		string statusText = segmentationPassed ? "PASS" : "PASS (segmentation: SKIP)";

		return (true, statusText, log.ToString());
	}

	// Mirrors AppConsole.LiteRT/Program.cs's RunSmokeTest: deliberately loads a nonexistent path
	// and asserts the native binding reports it as an exception rather than silently succeeding.
	private static bool RunTier1(StringBuilder log)
	{
		try
		{
			log.AppendLine("LiteRT Tier-1 smoke test (no model file required)");

			string abiVersion = LiteRtEnvironment.GetRuntimeAbiVersion();
			log.AppendLine($"Runtime ABI version: {abiVersion}");

			using LiteRtEnvironment environment = LiteRtEnvironment.Create();
			log.AppendLine("Environment created.");

			try
			{
				environment.LoadModelFromFile("/nonexistent/path/does-not-exist.tflite");
				log.AppendLine("FAIL: expected a LiteRtException for a nonexistent model path, but none was thrown.");
				return false;
			}
			catch (LiteRtException ex)
			{
				log.AppendLine($"OK: nonexistent model path correctly failed with: {ex.Message}");
			}

			log.AppendLine("LiteRT Tier-1 smoke test passed.");
			return true;
		}
		catch (Exception ex)
		{
			log.AppendLine($"FAIL: {ex.Message}");
			return false;
		}
	}

	// Mirrors AppConsole.LiteRT/Program.cs's RunTensorInferenceTest: real image classification
	// through the Create/Compile/TensorBuffer/Run pipeline against the bundled MobileNet-v2 model.
	private static bool RunClassificationTest(StringBuilder log, string modelPath, string imagePath, string labelsPath)
	{
		try
		{
			log.AppendLine("LiteRT tensor inference test (bundled MobileNet-v2 classifier)");

			using LiteRtEnvironment environment = LiteRtEnvironment.Create();
			using LiteRtModel model = environment.LoadModelFromFile(modelPath);

			LiteRtSignatureInfo signatureInfo = model.GetSignatureInfo(0);
			log.AppendLine($"Signature: '{signatureInfo.Key}' ({signatureInfo.InputNames.Count} input(s), {signatureInfo.OutputNames.Count} output(s))");

			LiteRtTensorShape inputShape = model.GetSignatureInputTensorShape(0, 0);
			LiteRtTensorShape outputShape = model.GetSignatureOutputTensorShape(0, 0);
			log.AppendLine($"Input  '{inputShape.Name}': {inputShape.ElementType}, shape [{string.Join(", ", inputShape.Dimensions)}]");
			log.AppendLine($"Output '{outputShape.Name}': {outputShape.ElementType}, shape [{string.Join(", ", outputShape.Dimensions)}]");

			using LiteRtCompiledModel compiledModel = LiteRtCompiledModel.Create(environment, model);

			int inputBufferSize = checked((int)compiledModel.GetInputBufferSize(0, 0));
			int outputBufferSize = checked((int)compiledModel.GetOutputBufferSize(0, 0));

			using LiteRtTensorBuffer inputBuffer = LiteRtTensorBuffer.CreateHostMemory(environment, inputShape.ElementType, inputShape.Dimensions, (nuint)inputBufferSize);
			using LiteRtTensorBuffer outputBuffer = LiteRtTensorBuffer.CreateHostMemory(environment, outputShape.ElementType, outputShape.Dimensions, (nuint)outputBufferSize);

			inputBuffer.Write(PreprocessClassificationImage(imagePath, inputShape, inputBufferSize));

			compiledModel.Run(signatureIndex: 0, [inputBuffer], [outputBuffer]);

			byte[] outputBytes = new byte[outputBufferSize];
			outputBuffer.Read(outputBytes);

			string[] labels = File.Exists(labelsPath) ? File.ReadAllLines(labelsPath) : [];
			AppendTopResults(log, outputShape, outputBytes, labels, topCount: 5);

			log.AppendLine("LiteRT tensor inference test passed.");
			return true;
		}
		catch (Exception ex)
		{
			log.AppendLine($"FAIL: {ex.Message}");
			return false;
		}
	}

	// Mirrors AppConsole.LiteRT/Program.cs's RunSegmentationTest: optional, skips cleanly (still
	// an overall PASS) if anything about it fails -- the classification test above is the one
	// that must succeed. The bool return lets the caller surface a SKIP in the status label
	// itself rather than only in a log line a reader might not scroll to.
	private static bool RunSegmentationTest(StringBuilder log, string modelPath, string imagePath)
	{
		try
		{
			log.AppendLine("LiteRT segmentation test (bundled MediaPipe Selfie Multiclass model)");
			string[] labels = ["background", "hair", "body-skin", "face-skin", "clothes", "others"];

			using LiteRtEnvironment environment = LiteRtEnvironment.Create();
			using LiteRtModel model = environment.LoadModelFromFile(modelPath);

			LiteRtSignatureInfo signatureInfo = model.GetSignatureInfo(0);
			log.AppendLine($"Signature: '{signatureInfo.Key}' ({signatureInfo.InputNames.Count} input(s), {signatureInfo.OutputNames.Count} output(s))");

			LiteRtTensorShape inputShape = model.GetSignatureInputTensorShape(0, 0);
			LiteRtTensorShape outputShape = model.GetSignatureOutputTensorShape(0, 0);

			using LiteRtCompiledModel compiledModel = LiteRtCompiledModel.Create(environment, model);

			int inputBufferSize = checked((int)compiledModel.GetInputBufferSize(0, 0));
			int outputBufferSize = checked((int)compiledModel.GetOutputBufferSize(0, 0));

			using LiteRtTensorBuffer inputBuffer = LiteRtTensorBuffer.CreateHostMemory(environment, inputShape.ElementType, inputShape.Dimensions, (nuint)inputBufferSize);
			using LiteRtTensorBuffer outputBuffer = LiteRtTensorBuffer.CreateHostMemory(environment, outputShape.ElementType, outputShape.Dimensions, (nuint)outputBufferSize);

			inputBuffer.Write(PreprocessSegmentationImage(imagePath, inputShape, inputBufferSize));

			compiledModel.Run(signatureIndex: 0, [inputBuffer], [outputBuffer]);

			byte[] outputBytes = new byte[outputBufferSize];
			outputBuffer.Read(outputBytes);

			AppendSegmentationBreakdown(log, outputShape, outputBytes, labels);
			log.AppendLine("LiteRT segmentation test passed.");
			return true;
		}
		catch (Exception ex)
		{
			log.AppendLine($"SKIP: segmentation test failed, treated as optional: {ex.Message}");
			return false;
		}
	}

	// Same resize-shorter-side-to-232/center-crop-224/ImageNet-normalize/NCHW-or-NHWC recipe as
	// AppConsole.LiteRT/Program.cs's PreprocessImage, for the same bundled MobileNet-v2 model.
	private static byte[] PreprocessClassificationImage(string imagePath, LiteRtTensorShape inputShape, int bufferSizeBytes)
	{
		(bool isNchw, bool isNhwc, int height, int width) = ValidateImageShape(inputShape);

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

		using SKBitmap resized = source.Resize(
			new SKImageInfo(resizedWidth, resizedHeight, source.ColorType, source.AlphaType),
			new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));

		int cropX = (resizedWidth - width) / 2;
		int cropY = (resizedHeight - height) / 2;
		using SKBitmap image = new(width, height, resized.ColorType, resized.AlphaType);
		resized.ExtractSubset(image, new SKRectI(cropX, cropY, cropX + width, cropY + height));

		const float meanR = 0.485f, meanG = 0.456f, meanB = 0.406f;
		const float stdR = 0.229f, stdG = 0.224f, stdB = 0.225f;

		byte[] buffer = new byte[bufferSizeBytes];
		Span<float> floatBuffer = MemoryMarshal.Cast<byte, float>(buffer.AsSpan());
		int planeSize = height * width;

		for (int y = 0; y < height; y++)
		{
			for (int x = 0; x < width; x++)
			{
				SKColor pixel = image.GetPixel(x, y);
				float r = (pixel.Red / 255f - meanR) / stdR;
				float g = (pixel.Green / 255f - meanG) / stdG;
				float b = (pixel.Blue / 255f - meanB) / stdB;
				WritePixel(floatBuffer, isNchw, planeSize, height, width, y, x, r, g, b);
			}
		}

		return buffer;
	}

	// Same direct-256x256-resize/[0,1]-scale recipe as AppConsole.LiteRT/Program.cs's
	// PreprocessSegmentationInput, for the same bundled MediaPipe Selfie Multiclass model.
	private static byte[] PreprocessSegmentationImage(string imagePath, LiteRtTensorShape inputShape, int bufferSizeBytes)
	{
		(bool isNchw, bool isNhwc, int height, int width) = ValidateImageShape(inputShape);

		using SKBitmap source = SKBitmap.Decode(imagePath) ?? throw new InvalidOperationException($"Could not decode image: {imagePath}");
		using SKBitmap image = source.Resize(
			new SKImageInfo(width, height, source.ColorType, source.AlphaType),
			new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.None));

		byte[] buffer = new byte[bufferSizeBytes];
		Span<float> floatBuffer = MemoryMarshal.Cast<byte, float>(buffer.AsSpan());
		int planeSize = height * width;

		for (int y = 0; y < height; y++)
		{
			for (int x = 0; x < width; x++)
			{
				SKColor pixel = image.GetPixel(x, y);
				WritePixel(floatBuffer, isNchw, planeSize, height, width, y, x, pixel.Red / 255f, pixel.Green / 255f, pixel.Blue / 255f);
			}
		}

		return buffer;
	}

	private static (bool IsNchw, bool IsNhwc, int Height, int Width) ValidateImageShape(LiteRtTensorShape inputShape)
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
		return (isNchw, isNhwc, height, width);
	}

	private static void WritePixel(Span<float> floatBuffer, bool isNchw, int planeSize, int height, int width, int y, int x, float r, float g, float b)
	{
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

	private static void AppendTopResults(StringBuilder log, LiteRtTensorShape outputShape, byte[] outputBytes, string[] labels, int topCount)
	{
		if (outputShape.ElementType != LiteRtElementType.Float32)
		{
			log.AppendLine($"Output tensor element type is {outputShape.ElementType}; skipping top-{topCount} (only Float32 output is decoded by this test).");
			return;
		}

		int count = outputBytes.Length / sizeof(float);
		(int Index, float Value)[] scored = new (int Index, float Value)[count];
		for (int i = 0; i < count; i++)
		{
			scored[i] = (i, BitConverter.ToSingle(outputBytes, i * sizeof(float)));
		}

		Array.Sort(scored, (a, b) => b.Value.CompareTo(a.Value));

		log.AppendLine($"Top-{topCount} of {count} classes:");
		for (int rank = 0; rank < Math.Min(topCount, scored.Length); rank++)
		{
			(int index, float value) = scored[rank];
			string label = index < labels.Length ? labels[index] : $"class_{index}";
			log.AppendLine($"  {rank + 1}. {label} (logit {value:F4})");
		}
	}

	private static void AppendSegmentationBreakdown(StringBuilder log, LiteRtTensorShape outputShape, byte[] outputBytes, string[] labels)
	{
		if (outputShape.ElementType != LiteRtElementType.Float32)
		{
			throw new NotSupportedException($"This segmentation decoder only supports a Float32 output tensor; the model's output is {outputShape.ElementType}.");
		}

		int[] dims = outputShape.Dimensions;
		int numClasses = labels.Length;
		bool isNchw = dims.Length == 4 && dims[1] == numClasses;
		int height = isNchw ? dims[2] : dims[1];
		int width = isNchw ? dims[3] : dims[2];
		int planeSize = height * width;

		ReadOnlySpan<float> scores = MemoryMarshal.Cast<byte, float>(outputBytes);
		long[] classPixelCounts = new long[numClasses];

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
			}
		}

		long totalPixels = (long)height * width;
		log.AppendLine($"Per-pixel class breakdown ({width}x{height} = {totalPixels} pixels):");
		for (int c = 0; c < numClasses; c++)
		{
			double percent = 100.0 * classPixelCounts[c] / totalPixels;
			log.AppendLine($"  {labels[c],-12} {percent,6:F2}%");
		}
	}

	// MauiAsset content lives inside the app package (an APK/bundle, not a plain filesystem
	// path), so it has to be copied out to a real file before any native API that takes a file
	// path can read it. Cached after first extraction since these assets never change at runtime.
	private static async Task<string> ExtractAssetAsync(string logicalName)
	{
		string destPath = Path.Combine(FileSystem.Current.CacheDirectory, logicalName.Replace('/', Path.DirectorySeparatorChar));
		if (!File.Exists(destPath))
		{
			Directory.CreateDirectory(Path.GetDirectoryName(destPath)!);
			using Stream source = await FileSystem.OpenAppPackageFileAsync(logicalName);
			using FileStream dest = File.Create(destPath);
			await source.CopyToAsync(dest);
		}

		return destPath;
	}
}
