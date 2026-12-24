namespace TestUseCasesConsumers.LiteRT.v20261215;

public partial class
                                        RepoRoot
{
    /*
    Walks up from the app's output directory to find the repo root, rather than hardcoding a fragile fixed number of
    ".." segments from AppContext.BaseDirectory. Marked by ".git" rather than "Directory.Build.props" -- every
    samples/ subfolder has its own
    Directory.Build.props importing the parent one, so that file alone does not identify the true root; ".git"
    only exists there. Same helper as AppConsole.LiteRTLM/AppConsole.LLamaCPP's Program.cs.
    */
    public static
        string?
                                        Find
                                        (
                                            string startDirectory
                                        )
    {
        DirectoryInfo? directory = new(startDirectory);

        // 20, not the original 12: a console app's own bin/Debug/net11.0/ nests only a few
        // levels below the repo root, but a MAUI app consuming this same library (see
        // samples/clients/multi-form-factor/MAUI/*) builds far deeper --
        // bin/Debug/net11.0-maccatalyst/maccatalyst-arm64/<App>.app/Contents/MonoBundle/, for
        // example -- so 12 silently fell one level short and always returned null there
        // (confirmed empirically: AppMAUI.LLamaCPP/MainPage.xaml.cs's own FindRepoRoot already
        // carried this same fix locally, which is how the gap was found -- this shared
        // RepoRoot.cs, used by TensorInference.cs/Segmentation.cs/Smoke.cs and this app's new
        // Pages/ModelDiscovery.cs, had not been updated to match).
        for (int i = 0; i < 20 && directory is not null; i++)
        {
            if
            (
                Directory.Exists(Path.Combine(directory.FullName, ".git"))
                || 
                File.Exists(Path.Combine(directory.FullName, ".git"))
            )
            {
                return directory.FullName;
            }

            directory = directory.Parent;
        }

        return null;
    }
}