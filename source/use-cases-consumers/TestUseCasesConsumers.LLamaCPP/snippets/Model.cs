using System.Text;

using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP.Batch;

namespace TestUseCasesConsumers.LLamaCPP.v20261215;

public partial class
                                        Model
{
    // Loads one model, applies its chat template (falling back to the raw prompt with a labeled
    // warning if the model has none), generates up to MaxNewTokens, and reports pass/fail rather
    // than letting an empty response or a native exception look like success. Used for both the
    // single-model and --all code paths above.
    public static
    (
        bool Success,
        string Message
    )
                                        RunOne
                                        (
                                            string modelPath,
                                            string prompt
                                        )
    {
        const int MaxNewTokens = 128;
        const uint ContextSize = 2048;
        const uint BatchSize = 512;

        try
        {
            using LlamaModel model = LlamaModel.Load(modelPath);
            using LlamaContext context = LlamaContext.Create(model, nCtx: ContextSize, nBatch: BatchSize, nThreads: 4);
            using LlamaSamplerChain sampler = LlamaSamplerChain.CreateGreedy();

            string formattedPrompt;
            bool usedChatTemplate;
            try
            {
                formattedPrompt = model.ApplyChatTemplate([("user", prompt)]);
                usedChatTemplate = true;
            }
            catch (LlamaException)
            {
                formattedPrompt = prompt;
                usedChatTemplate = false;
            }

            int[] promptTokens = context.Tokenize(formattedPrompt);
            if (promptTokens.Length > BatchSize)
            {
                return (false, $"FAIL: prompt tokenized to {promptTokens.Length} tokens, exceeding this sample's {BatchSize}-token batch capacity.");
            }

            if (promptTokens.Length + MaxNewTokens > ContextSize)
            {
                return (false, $"FAIL: prompt ({promptTokens.Length} tokens) + the {MaxNewTokens}-token generation budget would exceed this sample's {ContextSize}-token context.");
            }

            using LlamaBatch batch = LlamaBatch.Init(nTokens: promptTokens.Length);
            batch.SetSingleSequence(promptTokens);
            context.Decode(batch);

            StringBuilder response = new();
            for (int i = 0; i < MaxNewTokens; i++)
            {
                int nextToken = sampler.Sample(context);
                if (model.IsEndOfGeneration(nextToken))
                {
                    break;
                }

                response.Append(context.TokenToPiece(nextToken));

                if (i == MaxNewTokens - 1)
                {
                    // Budget exhausted -- no further sampling will happen, so skip the decode
                    // that would only feed a token nothing ever reads back.
                    break;
                }

                batch.SetSingleSequence([nextToken]);
                context.Decode(batch);
            }

            string templateNote = usedChatTemplate ? "chat template applied" : "no chat template available -- raw completion fallback used";
            if (response.Length == 0)
            {
                return (false, $"FAIL: model produced an empty response ({templateNote}).");
            }

            return (true, $"PASS ({templateNote})\nResponse: {response}");
        }
        catch (Exception ex)
        {
            return (false, $"FAIL: {ex.Message}");
        }
    }
    
}