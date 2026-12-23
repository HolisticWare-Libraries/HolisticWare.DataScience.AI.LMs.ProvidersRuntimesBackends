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
                                        Smoke
{
    public static
        int
                                        RunTest
                                        (                                            
                                        )
    {
        Console.WriteLine("LiteRT Tier-1 smoke test (balanced/CPU profile, no model file required)");

        string abiVersion = LiteRtEnvironment.GetRuntimeAbiVersion();
        Console.WriteLine($"Runtime ABI version: {abiVersion}");

        using LiteRtEnvironment environment = LiteRtEnvironment.Create();
        Console.WriteLine("Environment created.");

        try
        {
            environment.LoadModelFromFile("/nonexistent/path/does-not-exist.tflite");
            Console.WriteLine("FAIL: expected a LiteRtException for a nonexistent model path, but none was thrown.");
            return 1;
        }
        catch (LiteRtException ex)
        {
            Console.WriteLine($"OK: nonexistent model path correctly failed with: {ex.Message}");
        }

        Console.WriteLine("LiteRT Tier-1 smoke test passed.");

        return 0;
    }

    /* 
    Qwen2.5-1.5B-Instruct's .tflite graph 

    (see 

        scripts/download-models.cs's qwen2.5-1.5b-instruct-tflite entry
    and
        docs/prompts/p20261205-0803-model-in-different-formats/claude-code-sonnet-5/r01.md
    )
    is a full decoder-only LLM, not a vision model -- RunTensorInferenceTest's image preprocessing/postprocessing does not
    apply to it at all. And as documented at the top of this file, the plain LiteRT C API this project binds has no
    tokenizer or autoregressive-generation concept, so there is no way to make it actually "chat" the way
    AppConsole.LiteRTLM does with the same model's .litertlm file. This is deliberately only a forward-pass smoke test:
    load the graph, feed each declared input its own zero-filled placeholder tensor (this model's ai-edge-torch-generative
    conversion uses fixed shapes per signature, e.g. "multi-prefill-seq", so no dynamic dimension needs resolving), run
    one inference step, and report that it executed plus the output tensor's shape -- it never claims to have generated
    real text.
    */
    public static
        int
                                        RunTest
                                        (
                                            string? modelPathArg                                            
                                        )
    {
        const string DefaultRelativeModelPath = "externals/models/tflite/litert-community__Qwen2.5-1.5B-Instruct/Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv1280.tflite";

        string modelPath;

        if (modelPathArg is not null)
        {
            modelPath = modelPathArg;
        }
        else
        {
            string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
            modelPath = repoRoot is null ? DefaultRelativeModelPath : Path.Combine(repoRoot, DefaultRelativeModelPath);
        }

        modelPath = Path.GetFullPath(modelPath);

        if (!File.Exists(modelPath))
        {
            // Non-fatal, same reasoning as RunSegmentationTest's SKIP: this is an optional
            // extra download, so its absence isn't a failure of this sample.
            Console.WriteLine($"SKIP: LLM smoke-test model not found at '{modelPath}'.");
            Console.WriteLine("Run: dotnet run scripts/download-models.cs -- --model qwen2.5-1.5b-instruct-tflite");
            return 0;
        }

        Console.WriteLine("LiteRT LLM forward-pass smoke test (balanced/CPU profile) -- NOT real text generation, see comment above");
        Console.WriteLine($"Model: {modelPath}");
        Console.WriteLine();

        using LiteRtEnvironment environment = LiteRtEnvironment.Create();
        using LiteRtModel model = environment.LoadModelFromFile(modelPath);

        LiteRtSignatureInfo signatureInfo = model.GetSignatureInfo(0);
        Console.WriteLine($"Signature: '{signatureInfo.Key}' ({signatureInfo.InputNames.Count} input(s), {signatureInfo.OutputNames.Count} output(s))");

        using LiteRtCompiledModel compiledModel = LiteRtCompiledModel.Create(environment, model);

        List<LiteRtTensorBuffer> inputBuffers = [];
        List<LiteRtTensorBuffer> outputBuffers = [];
        try
        {
            for (int i = 0; i < signatureInfo.InputNames.Count; i++)
            {
                LiteRtTensorShape shape = model.GetSignatureInputTensorShape(0, i);
                int bufferSize = checked((int)compiledModel.GetInputBufferSize(0, i));
                LiteRtTensorBuffer buffer = LiteRtTensorBuffer.CreateHostMemory(environment, shape.ElementType, shape.Dimensions, (nuint)bufferSize);
                buffer.Write(new byte[bufferSize]);
                inputBuffers.Add(buffer);
                Console.WriteLine($"Input  '{shape.Name}': {shape.ElementType}, shape [{string.Join(", ", shape.Dimensions)}]");
            }

            for (int i = 0; i < signatureInfo.OutputNames.Count; i++)
            {
                LiteRtTensorShape shape = model.GetSignatureOutputTensorShape(0, i);
                int bufferSize = checked((int)compiledModel.GetOutputBufferSize(0, i));
                outputBuffers.Add(LiteRtTensorBuffer.CreateHostMemory(environment, shape.ElementType, shape.Dimensions, (nuint)bufferSize));
                Console.WriteLine($"Output '{shape.Name}': {shape.ElementType}, shape [{string.Join(", ", shape.Dimensions)}]");
            }

            compiledModel.Run(signatureIndex: 0, inputBuffers.ToArray(), outputBuffers.ToArray());

            Console.WriteLine();
            Console.WriteLine("LiteRT LLM forward-pass smoke test passed (graph loaded and executed; no text was decoded).");
            return 0;
        }
        finally
        {
            foreach (LiteRtTensorBuffer buffer in inputBuffers)
            {
                buffer.Dispose();
            }

            foreach (LiteRtTensorBuffer buffer in outputBuffers)
            {
                buffer.Dispose();
            }
        }

    }
    
}