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
                                        Results
{
    public static
        void
                                        PrintTop
                                        (
                                            LiteRtTensorShape outputShape,
                                            byte[] outputBytes,
                                            string[] labels,
                                            int topCount
                                        )
    {
        if (outputShape.ElementType != LiteRtElementType.Float32)
        {
            Console.WriteLine($"Output tensor element type is {outputShape.ElementType}; skipping top-{topCount} (only Float32 output is decoded by this test).");
            return;
        }

        int count = outputBytes.Length / sizeof(float);
        (int Index, float Value)[] scored = new (int Index, float Value)[count];
        for (int i = 0; i < count; i++)
        {
            scored[i] = (i, BitConverter.ToSingle(outputBytes, i * sizeof(float)));
        }

        Array.Sort(scored, (a, b) => b.Value.CompareTo(a.Value));

        Console.WriteLine($"Top-{topCount} of {count} classes:");
        for (int rank = 0; rank < Math.Min(topCount, scored.Length); rank++)
        {
            (int index, float value) = scored[rank];
            string label = index < labels.Length ? labels[index] : $"class_{index}";
            Console.WriteLine($"  {rank + 1}. {label} (logit {value:F4})");
        }
    }
}