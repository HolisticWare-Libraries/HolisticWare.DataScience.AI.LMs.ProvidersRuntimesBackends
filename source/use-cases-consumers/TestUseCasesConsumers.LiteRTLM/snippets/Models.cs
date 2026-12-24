namespace TestUseCasesConsumers.LiteRTLM.v20261215;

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
            ? "externals/models/litertlm"
            : Path.Combine(repoRoot, "externals/models/litertlm"));

        if (!Directory.Exists(modelsRoot))
        {
            Console.WriteLine($"FAIL: models directory not found at '{modelsRoot}'.");
            return 1;
        }

        // "*.litertlm" naturally excludes an interrupted download's "<name>.litertlm.part-<id>"
        // temp file -- download-models.cs only renames to the final ".litertlm" name after a
        // byte-count check passes (see docs/reports/20261202-samples-console-model-prompt-gaps-report.md
        // item #11), so no separate completeness check is needed here.
        // download-models.cs's litertlm/ bucket also carries speech models (Qwen3-TTS,
        // Kokoro-82M) alongside the chat ones -- this glob picks up every .litertlm file
        // regardless of modality, so running --all against the full catalog will legitimately
        // report those as FAIL (wrong task for this app's text-prompt-in/text-out path, not a
        // crash: RunOneModel's try/catch below turns whatever each one throws, or an empty
        // response, into a clean per-model FAIL line rather than aborting the whole run).
        string[] modelPaths = Directory.GetFiles(modelsRoot, "*.litertlm", SearchOption.AllDirectories);
        Array.Sort(modelPaths, StringComparer.Ordinal);

        if (modelPaths.Length == 0)
        {
            Console.WriteLine($"FAIL: no .litertlm models found under '{modelsRoot}'.");
            return 1;
        }

        Console.WriteLine($"LiteRT-LM multi-model prompt test (balanced/CPU profile) -- {modelPaths.Length} model(s)");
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