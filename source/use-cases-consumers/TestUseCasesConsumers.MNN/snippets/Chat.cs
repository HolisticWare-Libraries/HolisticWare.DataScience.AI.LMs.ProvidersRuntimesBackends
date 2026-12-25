using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.MNN;

namespace TestUseCasesConsumers.MNN;

public partial class
                                        Chat
{
    // Closes a gap found by Codex's review (see docs/prompts/p20261224-1450-MNN-bindings-
    // native-build/cloud-frontier/openai-codex/gpt-6-luna/r02.md): the original console sample
    // only ever sent one prompt through the plain mnn_llm_response_stream path -- nothing in
    // this repo exercised mnn_llm_response_chat_stream / apply_chat_template_messages (the
    // ChatMessages-based multi-turn path), even though MnnLlmEngine has carried
    // RespondChat/ResponseChatStream since the original implementation.
    //
    // Qwen2.5-0.5B-Instruct-MNN, not SmolLM2-135M-Instruct-MNN: MnnLlmEngine.cs's own doc
    // comments on ApplyChatTemplate/ResponseChatStream record that the SmolLM2 bundle's chat
    // template renders as the raw unwrapped last message (and streams no output at all) for
    // reasons not yet root-caused past "this specific model export", while Qwen2.5-0.5B
    // renders and streams multi-turn chat correctly -- use the model confirmed to work for a
    // use case specifically about the multi-turn path.
    public const string DefaultRelativeModelConfigPath =
        "externals/models/mnn/taobao-mnn__Qwen2.5-0.5B-Instruct-MNN/config.json";

    public static
        int
                                        RunTest
                                        (
                                            string modelConfigPath
                                        )
    {
        if (!File.Exists(modelConfigPath))
        {
            Console.WriteLine($"FAIL: model config not found at '{modelConfigPath}'.");
            return 1;
        }

        List<MnnChatMessage> messages =
        [
            new("system", "You are a terse geography assistant. Answer in one short sentence."),
            new("user", "What is the capital of France?"),
        ];

        using MnnLlmEngine engine = MnnLlmEngine.Create(modelConfigPath);
        if (!engine.Load())
        {
            Console.WriteLine($"FAIL: engine.Load() returned false for '{modelConfigPath}'.");
            return 1;
        }

        Console.WriteLine($"MNN version: {MnnLlmEngine.MnnVersion}");
        Console.WriteLine("Turn 1:");
        foreach (MnnChatMessage message in messages)
        {
            Console.WriteLine($"  {message.Role}: {message.Content}");
        }

        string firstResponse = engine.RespondChat(messages);
        Console.WriteLine($"  assistant: {firstResponse}");

        if (string.IsNullOrWhiteSpace(firstResponse))
        {
            Console.WriteLine("FAIL: first multi-turn RespondChat() call returned an empty response.");
            return 1;
        }

        // Second turn: append the assistant's own reply and a follow-up, to actually exercise
        // "multi-turn" (more than one call sharing growing history), not just a single
        // ChatMessages-shaped call.
        messages.Add(new MnnChatMessage("assistant", firstResponse));
        messages.Add(new MnnChatMessage("user", "And what language is spoken there?"));

        Console.WriteLine("Turn 2:");
        Console.WriteLine($"  user: {messages[^1].Content}");

        string secondResponse = engine.RespondChat(messages);
        Console.WriteLine($"  assistant: {secondResponse}");

        if (string.IsNullOrWhiteSpace(secondResponse))
        {
            Console.WriteLine("FAIL: second multi-turn RespondChat() call returned an empty response.");
            return 1;
        }

        Console.WriteLine("MNN multi-turn chat use case passed.");
        return 0;
    }
}
