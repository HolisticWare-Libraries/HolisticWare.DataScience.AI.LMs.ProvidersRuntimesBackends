// Runs a single text prompt through a local .litertlm model via the LiteRT-LM C API
// binding (LiteRtLmEngine/LiteRtLmSession). Unlike AppConsole.LiteRT (which binds the
// core LiteRT C API -- a raw tensor-in/tensor-out interpreter with no generation
// concept), this app can actually complete a text prompt, because LiteRT-LM's native API
// has a real tokenizer/session/generate-content pipeline built in. See
// docs/reports/20261202-samples-console-model-prompt-gaps-report.md for why
// AppConsole.LiteRT cannot do this.
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRTLM;


using System.Text.Json;

namespace TestUseCasesConsumers.LiteRTLM.v20261215;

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
        const string DefaultRelativeModelPath = "externals/models/litertlm/litert-community__SmolLM3-3B/SmolLM3-3B.litertlm";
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
            [{"type":"function","function":{"name":"add","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}}]
            """;

        try
        {
            using LiteRtLmEngine engine = LiteRtLmEngine.Create(modelPath);
            using LiteRtLmConversation conversation = engine.CreateConversation(toolsJson, maxOutputTokens: 128);
            string messageJson = JsonSerializer.Serialize(new { role = "user", content = prompt });
            string rawResponseJson = conversation.SendMessage(messageJson);
            LiteRtLmToolCallResponse response = LiteRtLmToolCallResponse.Parse(rawResponseJson);

            if (response.ToolCall is null)
            {
                Console.WriteLine("FAIL: LiteRT-LM did not return a tool call.");
                Console.WriteLine($"Response text: {response.Text ?? "<empty>"}");
                Console.WriteLine($"Raw response JSON: {rawResponseJson}");
                return 1;
            }

            LiteRtLmToolCall toolCall = response.ToolCall;
            if (!string.Equals(toolCall.Name, "add", StringComparison.Ordinal) ||
                !toolCall.Arguments.TryGetProperty("a", out JsonElement aElement) ||
                !toolCall.Arguments.TryGetProperty("b", out JsonElement bElement))
            {
                Console.WriteLine($"FAIL: unexpected LiteRT-LM tool call: {toolCall.Name}");
                return 1;
            }

            int sum = aElement.GetInt32() + bElement.GetInt32();
            Console.WriteLine($"PASS: LiteRT-LM requested add({aElement.GetInt32()}, {bElement.GetInt32()}) = {sum}");
            return 0;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"FAIL: LiteRT-LM tool smoke failed: {ex.Message}");
            return 1;
        }
    }
}