namespace AppMAUI.LLamaCPP.Pages;

// The shared TestUseCasesConsumers.LLamaCPP snippets (Smoke.RunTest, TensorInference-style
// tests in the other backends, etc.) report through Console.WriteLine, not a return value --
// that is their existing, already-tested console-app contract. Redirecting Console.Out for the
// duration of one call is a cheap way to reuse that exact contract from a page's log Editor
// instead of forking a second, UI-flavored copy of the same logic. Not thread-safe against a
// second concurrent call (Console.Out is process-global) -- fine here, since every page only
// ever has one smoke test running at a time (buttons disable themselves while running).
internal static class ConsoleCapture
{
    public static string Run(Action action)
    {
        TextWriter original = Console.Out;
        StringWriter writer = new();
        Console.SetOut(writer);
        try
        {
            action();
        }
        catch (Exception ex)
        {
            writer.WriteLine($"FAIL: unhandled exception: {ex}");
        }
        finally
        {
            Console.SetOut(original);
        }

        return writer.ToString();
    }
}
