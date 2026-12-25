// Runs a single text prompt through a local MNN LLM bundle (a taobao-mnn-style
// config.json + llm.mnn + llm.mnn.weight + tokenizer set) via the MnnLlmEngine wrapper
// around this repo's own externals/native/overlays/MNN-llm-c-api/mnn_llm_c_api.h shim --
// MNN ships no C API of its own for this module. See
// docs/prompts/p20261224-1450-MNN-bindings-native-build/cloud-frontier/
// anthropic-claude-code/sonnet-5/ for the native-build/binding work this sample exercises.
//
// --flavor picks which of the 4 MNN binding projects (balanced, .Time, .Space, .Debug) runs
// the prompt -- each is its own namespace/assembly with its own runtimes/osx-arm64/native/
// payload (unsuffixed dylibs for balanced, -time/-space/-debug suffixed for the others). The
// 4 MnnLlmEngine types are structurally identical but nominally distinct (no shared interface
// across flavor projects), so `dynamic` is used below to call Load/Respond through whichever
// one was selected, instead of hand-duplicating that flow 4 times.
using Balanced = Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.MNN;
using TimeFlavor = Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.MNN.Time;
using SpaceFlavor = Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.MNN.Space;
using DebugFlavor = Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.MNN.Debug;

const string DefaultRelativeModelPath = "externals/models/mnn/taobao-mnn__Qwen2.5-0.5B-Instruct-MNN/config.json";
const string DefaultPrompt = "What is the capital of France?";
string[] validFlavors = ["balanced", "time", "space", "debug"];

string flavor = "balanced";
bool chatMode = false;
List<string> positional = [];
for (int i = 0; i < args.Length; i++)
{
    if (string.Equals(args[i], "--flavor", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
    {
        flavor = args[++i].ToLowerInvariant();
    }
    else if (args[i].StartsWith("--flavor=", StringComparison.OrdinalIgnoreCase))
    {
        flavor = args[i]["--flavor=".Length..].ToLowerInvariant();
    }
    else if (string.Equals(args[i], "--chat", StringComparison.OrdinalIgnoreCase))
    {
        chatMode = true;
    }
    else
    {
        positional.Add(args[i]);
    }
}

if (Array.IndexOf(validFlavors, flavor) < 0)
{
    Console.WriteLine($"FAIL: unknown flavor '{flavor}'. Valid values: {string.Join(", ", validFlavors)}.");
    return 1;
}

string? repoRoot = FindRepoRoot(AppContext.BaseDirectory);

string configPath = positional.Count > 0
    ? positional[0]
    : (repoRoot is null ? DefaultRelativeModelPath : Path.Combine(repoRoot, DefaultRelativeModelPath));
string prompt = positional.Count > 1 ? positional[1] : DefaultPrompt;
configPath = Path.GetFullPath(configPath);

if (!File.Exists(configPath))
{
    Console.WriteLine($"FAIL: MNN config.json not found at '{configPath}'.");
    Console.WriteLine("Usage: AppConsole.MNN [--flavor balanced|time|space|debug] [--chat] [configPath] [prompt]");
    Console.WriteLine("Run scripts/download-models.cs --format mnn first if externals/models/mnn/ is empty.");
    return 1;
}

// --chat: multi-turn ChatMessages use case (mnn_llm_response_chat_stream /
// apply_chat_template_messages), via TestUseCasesConsumers.MNN's Chat snippet -- always the
// balanced flavor, since this exercises a use case, not the native-profile matrix; see
// TestUseCasesConsumers.MNN/snippets/Chat.cs's header comment for why.
if (chatMode)
{
    return TestUseCasesConsumers.MNN.Chat.RunTest(configPath);
}

dynamic engine;
string mnnVersion;
switch (flavor)
{
    case "time":
        engine = TimeFlavor.MnnLlmEngine.Create(configPath);
        mnnVersion = TimeFlavor.MnnLlmEngine.MnnVersion;
        break;
    case "space":
        engine = SpaceFlavor.MnnLlmEngine.Create(configPath);
        mnnVersion = SpaceFlavor.MnnLlmEngine.MnnVersion;
        break;
    case "debug":
        engine = DebugFlavor.MnnLlmEngine.Create(configPath);
        mnnVersion = DebugFlavor.MnnLlmEngine.MnnVersion;
        break;
    default:
        engine = Balanced.MnnLlmEngine.Create(configPath);
        mnnVersion = Balanced.MnnLlmEngine.MnnVersion;
        break;
}

using (engine as IDisposable)
{
    Console.WriteLine($"MNN (libMNN/libllm, {mnnVersion}) prompt sample (CPU) -- flavor: {flavor}");
    Console.WriteLine($"Config: {configPath}");
    Console.WriteLine($"Prompt: {prompt}");
    Console.WriteLine();

    if (!engine.Load())
    {
        Console.WriteLine("FAIL: mnn_llm_load returned false -- the model/tokenizer referenced by this config.json could not be opened.");
        return 1;
    }

    string response = engine.Respond(prompt);
    Console.WriteLine("Response:");
    Console.WriteLine(response);
}

return 0;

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
