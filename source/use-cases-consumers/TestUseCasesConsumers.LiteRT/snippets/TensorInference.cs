// This app binds the core LiteRT C API: a raw tensor-in/tensor-out TFLite interpreter with
// no tokenizer or text-generation concept. It can (and does, below) run real vision models
// -- image classification and per-pixel body-part segmentation -- but it architecturally
// cannot run a text prompt. For that, see the sibling AppConsole.LiteRTLM sample, which
// binds LiteRT-LM's separate litert_lm_* API against local .litertlm language models. See
// docs/reports/20261202-samples-console-model-prompt-gaps-report.md for why these are two
// different apps rather than one.
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRT.Native;

namespace TestUseCasesConsumers.LiteRT.v20261215;

public partial class
                                        TensorInference
{
    /*
    The core LiteRT C API this project binds has no tokenizer/generation concept -- it is a raw tensor-in/tensor-out
    interpreter 
    (see
        readme.md
    and
        docs/reports/20261202-samples-console-model-prompt-gaps-report.md).
    
    A real text prompt is AppConsole.LiteRTLM's job. This is the "more than a smoke test" this binding can actually
    do: 
    
    a real inference through the full Create/Compile/TensorBuffer/Run pipeline
    against a real local .tflite model, with a real decoded photo (assets/Welsh_Springer_Spaniel.jpg,
    via SkiaSharp) preprocessed exactly as the model card documents -- see
    assets/README.md for the resize/crop/normalize recipe and label-list provenance.
    */
    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        const string DefaultRelativeModelPath = "externals/models/tflite/litert-community__MobileNet-v2/mobilenet_v2.tflite";

        string modelPath;
        if (args.Length > 0)
        {
            modelPath = args[0];
        }
        else
        {
            string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
            modelPath = repoRoot is null ? DefaultRelativeModelPath : Path.Combine(repoRoot, DefaultRelativeModelPath);
        }

        modelPath = Path.GetFullPath(modelPath);

        // The bundled default image/labels are copied to the output directory next to the exe
        // (see the csproj's <None CopyToOutputDirectory> items), so they resolve relative to
        // AppContext.BaseDirectory regardless of the working directory the app is launched from.
        string imagePath = args.Length > 1
                                ? Path.GetFullPath(args[1])
                                : Path.Combine
                                            (
                                                AppContext.BaseDirectory,
                                                "assets",
                                                "Welsh_Springer_Spaniel.jpg"
                                            );
        string labelsPath = Path.Combine(AppContext.BaseDirectory, "assets", "imagenet_labels.txt");

        if (!File.Exists(modelPath))
        {
            Console.WriteLine($"FAIL: model file not found at '{modelPath}'.");
            Console.WriteLine("Usage: AppConsole.LiteRT [modelPath] [imagePath]");
            return 1;
        }

        if (!File.Exists(imagePath))
        {
            Console.WriteLine($"FAIL: image file not found at '{imagePath}'.");
            Console.WriteLine("Usage: AppConsole.LiteRT [modelPath] [imagePath]");
            return 1;
        }

        Console.WriteLine("LiteRT tensor inference test (balanced/CPU profile)");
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

        inputBuffer.Write(Image.Preprocess(imagePath, inputShape, inputBufferSize));

        compiledModel.Run(signatureIndex: 0, [inputBuffer], [outputBuffer]);

        byte[] outputBytes = new byte[outputBufferSize];
        outputBuffer.Read(outputBytes);

        string[] labels = File.Exists(labelsPath) ? File.ReadAllLines(labelsPath) : [];
        Results.PrintTop(outputShape, outputBytes, labels, topCount: 5);

        Console.WriteLine();
        Console.WriteLine("LiteRT tensor inference test passed.");

        return 0;
    }

}