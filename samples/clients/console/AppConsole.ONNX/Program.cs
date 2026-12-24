// Runs a single text prompt through a local .onnx model via the OnnxEngine/OnnxSession
// wrapper around the official Microsoft.ML.OnnxRuntime API. Unlike LiteRT-LM's native
// session API (LiteRtLmEngine/LiteRtLmSession.GenerateContent), plain ONNX Runtime has no
// built-in Generate() -- OnnxSession hand-writes the autoregressive KV-cache decode loop
// against the raw Hugging Face Optimum decoder-only graph. See
// docs/prompts/p20261205-0803-model-in-different-formats/claude-code-sonnet-5/r01.md
// for why this app previously shipped as an unmodified copy of AppConsole.LLamaCPP.
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.ONNX;
using System.Text.Json;
using TestUseCasesConsumers.ONNX;

const string DefaultRelativeModelPath = "externals/models/onnx/onnx-community__Qwen2.5-1.5B-Instruct/onnx/model_quantized.onnx";
const string DefaultPrompt = "What is the capital of France?";

string? repoRoot = FindRepoRoot(AppContext.BaseDirectory);

if (args.Length > 0 && args[0] == "--ocr")
{
    return OcrText.RunTest(args[1..]);
}

if (args.Length > 0 && args[0] == "--tools")
{
    return RunToolSmoke(repoRoot, args.Length > 1 ? args[1] : null, args.Length > 2 ? args[2] : "What is 17 plus 25? Use the add tool.");
}

if (args.Length > 0 && args[0] == "--all")
{
    return RunAllModels(repoRoot, args.Length > 1 ? args[1] : DefaultPrompt);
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
    Console.WriteLine("Usage: AppConsole.ONNX [modelPath] [prompt]");
    Console.WriteLine("       AppConsole.ONNX --all [prompt]   (runs every .onnx model under externals/models/onnx/)");
    return 1;
}

Console.WriteLine("ONNX Runtime prompt sample (CPU, greedy decode)");
Console.WriteLine($"Model: {modelPath}");
Console.WriteLine($"Prompt: {prompt}");
Console.WriteLine();

(bool success, string message) = RunOneModel(modelPath, prompt);
Console.WriteLine(message);
return success ? 0 : 1;

static int RunAllModels(string? repoRoot, string prompt)
{
    string modelsRoot = Path.GetFullPath(repoRoot is null
        ? "externals/models/onnx"
        : Path.Combine(repoRoot, "externals/models/onnx"));

    if (!Directory.Exists(modelsRoot))
    {
        Console.WriteLine($"FAIL: models directory not found at '{modelsRoot}'.");
        return 1;
    }

    string[] modelPaths = Directory.GetFiles(modelsRoot, "*.onnx", SearchOption.AllDirectories);
    Array.Sort(modelPaths, StringComparer.Ordinal);

    if (modelPaths.Length == 0)
    {
        Console.WriteLine($"FAIL: no .onnx models found under '{modelsRoot}'.");
        return 1;
    }

    Console.WriteLine($"ONNX Runtime multi-model prompt test (CPU, greedy decode) -- {modelPaths.Length} model(s)");
    Console.WriteLine($"Prompt: {prompt}");
    Console.WriteLine();

    int failureCount = 0;
    foreach (string modelPath in modelPaths)
    {
        Console.WriteLine($"=== {Path.GetFileName(modelPath)} ===");
        (bool success, string message) = RunOneModel(modelPath, prompt);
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

// Loads one model, generates a response, and reports pass/fail rather than letting an empty
// response or an exception (e.g. a graph missing the expected past_key_values/logits names)
// look like success. Used for both the single-model and --all code paths above.
static (bool Success, string Message) RunOneModel(string modelPath, string prompt)
{
    try
    {
        using OnnxEngine engine = OnnxEngine.Create(modelPath);
        using OnnxSession session = engine.CreateSession(maxOutputTokens: 256);

        string response = session.GenerateContent(prompt);
        if (string.IsNullOrEmpty(response))
        {
            return (false, "FAIL: model produced an empty response.");
        }

        return (true, $"PASS\nResponse: {response}");
    }
    catch (Exception ex)
    {
        return (false, $"FAIL: {ex.Message}");
    }
}

static int RunToolSmoke(string? repoRoot, string? modelPath, string prompt)
{
    const string DefaultRelativeModelPath = "externals/models/onnx/onnx-community__Qwen2.5-1.5B-Instruct/onnx/model_quantized.onnx";
    modelPath = modelPath is null
        ? (repoRoot is null ? DefaultRelativeModelPath : Path.Combine(repoRoot, DefaultRelativeModelPath))
        : modelPath;
    modelPath = Path.GetFullPath(modelPath);

    if (!File.Exists(modelPath))
    {
        Console.WriteLine($"FAIL: tool-call model file not found at '{modelPath}'.");
        return 1;
    }

    const string toolsJson =
        """
        [{"name":"add","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}]
        """;

    try
    {
        using OnnxEngine engine = OnnxEngine.Create(modelPath);
        using OnnxSession session = engine.CreateSession(maxOutputTokens: 128);
        OnnxToolCallResponse response = session.GenerateContentWithTools(prompt, toolsJson);

        if (response.ToolCall is null)
        {
            Console.WriteLine("FAIL: ONNX Runtime did not return a parseable tool call.");
            Console.WriteLine($"Response: {response.Text ?? "<empty>"}");
            return 1;
        }

        if (!string.Equals(response.ToolCall.Name, "add", StringComparison.Ordinal) ||
            !response.ToolCall.Arguments.TryGetProperty("a", out JsonElement aElement) ||
            !response.ToolCall.Arguments.TryGetProperty("b", out JsonElement bElement))
        {
            Console.WriteLine($"FAIL: unexpected ONNX tool call: {response.ToolCall.Name}");
            return 1;
        }

        int sum = aElement.GetInt32() + bElement.GetInt32();
        Console.WriteLine($"PASS: ONNX Runtime requested add({aElement.GetInt32()}, {bElement.GetInt32()}) = {sum}");
        return 0;
    }
    catch (Exception ex)
    {
        Console.WriteLine($"FAIL: ONNX tool smoke failed: {ex.Message}");
        return 1;
    }
}

// Walks up from the app's output directory to find the repo root, rather than
// hardcoding a fragile fixed number of ".." segments from AppContext.BaseDirectory.
// Marked by ".git" rather than "Directory.Build.props" -- every samples/ subfolder
// (samples/, samples/clients/, samples/clients/console/) has its own
// Directory.Build.props importing the parent one, so that file alone does not
// identify the true root; ".git" only exists there.
static string? FindRepoRoot(string startDirectory)
{
    DirectoryInfo? directory = new(startDirectory);
    for (int i = 0; i < 12 && directory is not null; i++)
    {
        if (Directory.Exists(Path.Combine(directory.FullName, ".git")) || File.Exists(Path.Combine(directory.FullName, ".git")))
        {
            return directory.FullName;
        }

        directory = directory.Parent;
    }

    return null;
}
