using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP.Batch;

namespace TestUseCasesConsumers.LLamaCPP.v20261215;

public partial class
                                        Prompt
{
    public static
        int
                                        RunTest
                                        (
                                            string[] args
                                        )
    {
        // Qwen2.5-1.5B-Instruct, Q4_K_M: picked as the default (rather than SmolLM3-3B) because
        // it's this repo's 4-format benchmark model -- confirmed to also load as .tflite,
        // .litertlm, and .onnx (see AppConsole.LiteRT/LiteRTLM/ONNX), so the same model/prompt
        // runs through all four backends by default, not just this one. SmolLM3-3B,
        // gemma-3n-E2B/E4B-it and LFM2.5-2.6B are also present locally and work as a modelPath
        // override, or via --all below. (An earlier default pointed at
        // externals/models/gguf/bartowski__.../SmolLM3-3B-Q4_K_M.gguf, a community quant from
        // before the catalog was corrected to the official ggml-org repo -- that path is absent
        // on a fresh download-models.cs run and was never actually the catalog's SmolLM3 entry.)
        const string DefaultRelativeModelPath = "externals/models/gguf/Qwen__Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf";
        const string DefaultPrompt = "What is the capital of France?";

        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);

        if (args.Length > 0 && args[0] == "--tools")
        {
            return Tool.RunSmoke(repoRoot, args.Length > 1 ? args[1] : null, args.Length > 2 ? args[2] : "What is 17 plus 25? Use the add tool.");
        }

        if (args.Length > 0 && args[0] == "--all")
        {
            return Models.RunAll(repoRoot, args.Length > 1 ? args[1] : DefaultPrompt);
        }

        string modelPath;
        if (args.Length > 0)
        {
            modelPath = args[0];
        }
        else
        {
            modelPath = repoRoot is null ? DefaultRelativeModelPath : Path.Combine(repoRoot, DefaultRelativeModelPath);
        }

        string prompt = args.Length > 1 ? args[1] : DefaultPrompt;
        modelPath = Path.GetFullPath(modelPath);

        if (!File.Exists(modelPath))
        {
            Console.WriteLine($"FAIL: model file not found at '{modelPath}'.");
            Console.WriteLine("Usage: AppConsole.LLamaCPP [modelPath] [prompt]");
            Console.WriteLine("       AppConsole.LLamaCPP --all [prompt]   (runs every .gguf model under externals/models/gguf/)");
            return 1;
        }

        Console.WriteLine("LLamaCPP prompt test (balanced/CPU profile)");
        Console.WriteLine($"Model: {modelPath}");
        Console.WriteLine($"Prompt: {prompt}");
        Console.WriteLine();

        (bool success, string message) = Model.RunOne(modelPath, prompt);
        Console.WriteLine(message);

        return success ? 0 : 1;
    }
    
}