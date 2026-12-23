
using TestUseCasesConsumers.LiteRTLM.v20261215;

// Qwen2.5-1.5B-Instruct: picked as the default (rather than gemma-4-E4B-it) because it's
// this repo's 4-format benchmark model -- confirmed to also load as .gguf, .tflite, and
// .onnx (see AppConsole.LLamaCPP/LiteRT/ONNX), so the same model/prompt runs through all
// four backends by default, not just this one. Verified to produce real generated text
// end-to-end on this machine, same as gemma-4-E4B-it (still present locally and available
// as a modelPath override, or via --all below). gemma-4-E2B-it.litertlm hits a "Section
// not found: SP_Tokenizer" warning and always returns an empty response -- a packaging
// issue specific to that file, not this binding (see readme.md's "Known native-asset gaps").
const string DefaultRelativeModelPath = "externals/models/litertlm/litert-community__Qwen2.5-1.5B-Instruct/Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv4096.litertlm";
const string DefaultPrompt = "What is the capital of France?";

string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);

if (args.Length > 0 && args[0] == "--ocr")
{
    return OcrText.RunTest(args[1..]);
}

if (args.Length > 0 && args[0] == "--tools")
{
    return Tool.RunSmoke(repoRoot, args.Length > 1 ? args[1] : null, args.Length > 2 ? args[2] : "Call the add tool with integers 17 and 25. Return tool call only.");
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
    Console.WriteLine("Usage: AppConsole.LiteRTLM [modelPath] [prompt]");
    Console.WriteLine("       AppConsole.LiteRTLM --all [prompt]   (runs every .litertlm model under externals/models/litertlm/)");
    return 1;
}

Console.WriteLine("LiteRT-LM prompt sample (balanced/CPU profile)");
Console.WriteLine($"Model: {modelPath}");
Console.WriteLine($"Prompt: {prompt}");
Console.WriteLine();

(bool success, string message) = Model.RunOne(modelPath, prompt);
Console.WriteLine(message);
return success ? 0 : 1;
