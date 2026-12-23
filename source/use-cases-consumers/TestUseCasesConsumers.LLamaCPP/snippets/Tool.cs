using System.Text;
using System.Text.Json;

using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP;
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LLamaCPP.Batch;

namespace TestUseCasesConsumers.LLamaCPP.v20261215;

public partial class
                                        Tool
{
    public static
        int
                                        RunSmoke
                                        (
                                            string? repoRoot,
                                            string? modelPath,
                                            string prompt
                                        )
    {
        const string DefaultRelativeModelPath = "externals/models/gguf/Qwen__Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf";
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

        const int MaxNewTokens = 128;
        const uint ContextSize = 2048;
        const uint BatchSize = 512;

        try
        {
            using LlamaModel model = LlamaModel.Load(modelPath);
            using LlamaContext context = LlamaContext.Create(model, nCtx: ContextSize, nBatch: BatchSize, nThreads: 4);
            using LlamaSamplerChain sampler = LlamaSamplerChain.CreateGreedy();

            string systemPrompt = LlamaToolCallResponse.BuildToolSystemPrompt(toolsJson);
            string formattedPrompt = model.ApplyChatTemplate(
                [("system", systemPrompt), ("user", prompt)],
                addAssistant: true);
            int[] promptTokens = context.Tokenize(formattedPrompt);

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
                batch.SetSingleSequence([nextToken]);
                context.Decode(batch);
            }

            LlamaToolCallResponse result = LlamaToolCallResponse.Parse(response.ToString());
            if (result.ToolCall is null)
            {
                Console.WriteLine("FAIL: llama.cpp did not return a parseable tool call.");
                Console.WriteLine($"Response: {result.Text ?? "<empty>"}");
                return 1;
            }

            if (!string.Equals(result.ToolCall.Name, "add", StringComparison.Ordinal) ||
                !result.ToolCall.Arguments.TryGetProperty("a", out JsonElement aElement) ||
                !result.ToolCall.Arguments.TryGetProperty("b", out JsonElement bElement))
            {
                Console.WriteLine($"FAIL: unexpected llama.cpp tool call: {result.ToolCall.Name}");
                return 1;
            }

            int sum = aElement.GetInt32() + bElement.GetInt32();
            Console.WriteLine($"PASS: llama.cpp requested add({aElement.GetInt32()}, {bElement.GetInt32()}) = {sum}");
            return 0;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"FAIL: llama.cpp tool smoke failed: {ex.Message}");
            return 1;
        }
    }
}