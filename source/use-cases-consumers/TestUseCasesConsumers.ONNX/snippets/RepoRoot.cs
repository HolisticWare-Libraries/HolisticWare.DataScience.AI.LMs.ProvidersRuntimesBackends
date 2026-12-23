namespace TestUseCasesConsumers.ONNX;

public partial class
                                        RepoRoot
{
    /*
    Walks up from the app's output directory to find the repo root, rather than hardcoding a fragile fixed number of
    ".." segments from AppContext.BaseDirectory. Marked by ".git" rather than "Directory.Build.props" -- every
    samples/ subfolder has its own Directory.Build.props importing the parent one, so that file alone does not
    identify the true root; ".git" only exists there. Same helper as TestUseCasesConsumers.LiteRT's RepoRoot.cs.
    */
    public static
        string?
                                        Find
                                        (
                                            string startDirectory
                                        )
    {
        DirectoryInfo? directory = new(startDirectory);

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
