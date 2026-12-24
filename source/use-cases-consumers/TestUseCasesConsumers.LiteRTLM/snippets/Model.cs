// Runs a single text prompt through a local .litertlm model via the LiteRT-LM C API
// binding (LiteRtLmEngine/LiteRtLmSession). Unlike AppConsole.LiteRT (which binds the
// core LiteRT C API -- a raw tensor-in/tensor-out interpreter with no generation
// concept), this app can actually complete a text prompt, because LiteRT-LM's native API
// has a real tokenizer/session/generate-content pipeline built in. See
// docs/reports/20261202-samples-console-model-prompt-gaps-report.md for why
// AppConsole.LiteRT cannot do this.
using Core.Data.Science.ArtificialIntelligence.Generative.InferenceProvidersRuntimesBackends.LiteRTLM;

namespace TestUseCasesConsumers.LiteRTLM.v20261215;

public partial class
                                        Model
{
    // Loads one model, generates a response, and reports pass/fail rather than letting an empty
    // response (e.g. gemma-4-E2B-it.litertlm's known packaging quirk, see readme.md) or a native
    // exception look like success. Used for both the single-model and --all code paths above.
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
        try
        {
            using LiteRtLmEngine engine = LiteRtLmEngine.Create(modelPath);
            using LiteRtLmSession session = engine.CreateSession(maxOutputTokens: 256);

            string response = session.GenerateContent(prompt);
            if (string.IsNullOrEmpty(response))
            {
                return (false, "FAIL: model produced an empty response.");
            }

            return (true, $"PASS\nResponse: {response}");
        }
        catch (Exception ex)
        {
            return (false, $"FAIL: {ex.Message}");
        }
    }
}