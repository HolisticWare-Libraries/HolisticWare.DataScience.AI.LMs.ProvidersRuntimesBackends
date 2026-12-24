namespace AppMAUI.LLamaCPP.Pages;

// The shared TestUseCasesConsumers.LLamaCPP snippets (Smoke.RunTest, TensorInference-style
// tests in the other backends, etc.) report through Console.WriteLine, not a return value --
// that is their existing, already-tested console-app contract. Redirecting Console.Out for the
// duration of one call is a cheap way to reuse that exact contract from a page's log Editor
// instead of forking a second, UI-flavored copy of the same logic.
//
// [overlay fix, 2026-12-23] Console.Out is process-global: two concurrent Run calls (e.g. one
// started from the Init page's "Run" and another from the Chat page's send on a different
// tab -- a per-page "only one running at a time" button-disable guard does not stop that, since
// nothing stops the user switching tabs mid-run) would otherwise race on which capture wins and
// which caller's output silently vanishes into the other's StringWriter. Serialize all calls in
// this process with a semaphore instead: a second caller queues rather than racing. Addresses the
// independent review's "Console Out Capture Is Process-Global" finding without rewriting every
// snippet's Console.WriteLine contract into return values (a larger, separate change). Every call
// site already runs this off the UI thread via Task.Run, so blocking here cannot deadlock it.
internal static class ConsoleCapture
{
    private static readonly SemaphoreSlim s_gate = new(1, 1);

    public static string Run(Action action)
    {
        s_gate.Wait();
        try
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
        finally
        {
            s_gate.Release();
        }
    }
}
