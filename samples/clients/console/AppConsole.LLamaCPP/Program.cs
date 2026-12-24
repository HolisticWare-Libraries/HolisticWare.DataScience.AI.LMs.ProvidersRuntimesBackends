// Tier-1 smoke test for the LLamaCPP [LibraryImport] bindings (balanced profile). Requires no model file:
// exercises backend init/free, the batch wrapper's allocate/fill/dispose lifecycle (no model/context
// needed for this part -- llama_batch_init/free stand alone), and confirms the native library actually
// loads on this platform.
//
// Tier-2: runs a real prompt through a local GGUF model via LlamaModel/LlamaContext/LlamaSamplerChain --
// load model, tokenize, then a decode/sample/detokenize loop until end-of-generation or a token budget.
// Mirrors AppConsole.LiteRTLM's prompt test. See
// docs/reports/20261202-samples-console-model-prompt-gaps-report.md (Phase 1) for why this was added:
// this binding already exposed every piece needed, but nothing in the repo called them together.

using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP.Batch;

using TestUseCasesConsumers.LLamaCPP.v20261215;
;

// llama.cpp/ggml log to stderr by default (model metadata dump, per-layer KV-cache/graph
// reservation detail, etc.) -- useful when debugging a native build, but pure noise for this
// sample's own PASS/FAIL/Response output. Quiet by default; set LLAMACPP_VERBOSE=1 to see it.
if (Environment.GetEnvironmentVariable("LLAMACPP_VERBOSE") is null)
{
    LlamaBackend.SetLogCallback((_, _) => { });
}

LlamaBackend.Init();
try
{
    if (args.Length > 0 && args[0] == "--tts")
    {
        return Tts.RunTest(args[1..]);
    }

    if (args.Length > 0 && args[0] == "--stt")
    {
        return Stt.RunTest(args[1..]);
    }

    if (args.Length > 0 && args[0] == "--ocr")
    {
        return Ocr.RunTest(args[1..]);
    }

    Smoke.RunTest();
    Console.WriteLine();
    return Prompt.RunTest(args);
}
finally
{
    LlamaBackend.Free();
}
