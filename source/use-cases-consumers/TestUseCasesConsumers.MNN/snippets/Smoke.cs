using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.MNN;

namespace TestUseCasesConsumers.MNN;

public partial class
                                        Smoke
{
    // Tier-1, no model file required (same spirit as TestUseCasesConsumers.LLamaCPP's
    // Smoke.RunTest, which only exercises LlamaBatch's allocate/fill/capacity-check round trip
    // without loading a model): MnnVersion is a static P/Invoke call
    // (mnn_llm_get_mnn_version()) that works before any handle exists, so it is enough to prove
    // the native shim actually loaded and resolved correctly.
    public static
        void
                                        RunTest
                                        (
                                        )
    {
        string version = MnnLlmEngine.MnnVersion;
        if (string.IsNullOrWhiteSpace(version))
        {
            throw new InvalidOperationException("mnn_llm_get_mnn_version() returned an empty string -- the native shim did not load correctly.");
        }

        Console.WriteLine($"MNN version: {version}");
        Console.WriteLine("MNN Tier-1 smoke test passed.");
    }
}
