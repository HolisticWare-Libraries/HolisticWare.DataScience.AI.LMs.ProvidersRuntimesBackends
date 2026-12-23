using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP.Batch;

namespace TestUseCasesConsumers.LLamaCPP.v20261215;

public partial class
                                        Smoke
{
    public static
        void
                                        RunTest
                                        (                                            
                                        )
    {
        Console.WriteLine($"llama.cpp version: {LlamaBackend.Version}");
        Console.WriteLine($"Supports mmap: {LlamaBackend.SupportsMmap}");
        Console.WriteLine($"Supports mlock: {LlamaBackend.SupportsMlock}");
        Console.WriteLine($"Supports GPU offload: {LlamaBackend.SupportsGpuOffload}");
        Console.WriteLine();
        Console.WriteLine(LlamaBackend.SystemInfo);

        using (LlamaBatch batch = LlamaBatch.Init(nTokens: 16))
        {
            int[] prompt = [1, 2, 3, 4, 5];
            batch.SetSingleSequence(prompt);
            if (batch.TokenCount != prompt.Length)
            {
                throw new InvalidOperationException($"Expected TokenCount {prompt.Length}, got {batch.TokenCount}.");
            }

            int[] nextTokens = [6, 7];
            batch.SetSingleSequence(nextTokens);
            if (batch.TokenCount != nextTokens.Length)
            {
                throw new InvalidOperationException($"Expected TokenCount {nextTokens.Length}, got {batch.TokenCount}.");
            }

            try
            {
                batch.SetSingleSequence(new int[100]);
                throw new InvalidOperationException("Expected an ArgumentOutOfRangeException for a batch over capacity.");
            }
            catch (ArgumentOutOfRangeException)
            {
                // expected: 100 tokens exceeds the 16-token capacity requested above.
            }

            Console.WriteLine("LlamaBatch allocate/fill/capacity-check round trip passed (two sequential SetSingleSequence calls, auto-tracked positions 0-4 then 5-6).");
        }

        Console.WriteLine("LLamaCPP Tier-1 smoke test passed.");

        return;
    }
    
}