namespace TestUseCasesConsumers.LLamaCPP.v20261215;

public partial class
                                        Models
{
    public static
        int
                                        RunAll
                                        (
                                            string? repoRoot,
                                            string prompt
                                        )
    {
        string modelsRoot = Path.GetFullPath(repoRoot is null
            ? "externals/models/gguf"
            : Path.Combine(repoRoot, "externals/models/gguf"));

        if (!Directory.Exists(modelsRoot))
        {
            Console.WriteLine($"FAIL: models directory not found at '{modelsRoot}'.");
            return 1;
        }

        // "*.gguf" naturally excludes externals/models/gguf/ggerganov__whisper.cpp/ggml-tiny.bin --
        // a whisper.cpp acoustic model, not a chat-capable causal LM, and not a .gguf file at all
        // (see docs/reports/20261202-samples-console-model-prompt-gaps-report.md item #13).
        string[] modelPaths = Directory.GetFiles(modelsRoot, "*.gguf", SearchOption.AllDirectories);
        Array.Sort(modelPaths, StringComparer.Ordinal);

        if (modelPaths.Length == 0)
        {
            Console.WriteLine($"FAIL: no .gguf models found under '{modelsRoot}'.");
            return 1;
        }

        Console.WriteLine($"LLamaCPP multi-model prompt test (balanced/CPU profile) -- {modelPaths.Length} model(s)");
        Console.WriteLine($"Prompt: {prompt}");
        Console.WriteLine();

        int failureCount = 0;
        foreach (string modelPath in modelPaths)
        {
            Console.WriteLine($"=== {Path.GetFileName(modelPath)} ===");
            (bool success, string message) = Model.RunOne(modelPath, prompt);
            Console.WriteLine(message);
            Console.WriteLine();
            if (!success)
            {
                failureCount++;
            }
        }

        Console.WriteLine($"Summary: {modelPaths.Length - failureCount}/{modelPaths.Length} model(s) passed.");

        return failureCount == 0 ? 0 : 1;
    }
}