namespace TestUseCasesConsumers.MNN;

public partial class
                                        RepoRoot
{
    // Same helper, same reasoning, as TestUseCasesConsumers.LLamaCPP/snippets/RepoRoot.cs:
    // walks up from the app's output directory looking for ".git" (present only at the true
    // repo root, unlike Directory.Build.props which every samples/ subfolder also has its own
    // copy of) rather than hardcoding a fixed number of ".." segments.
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
            if (Directory.Exists(Path.Combine(directory.FullName, ".git")) || File.Exists(Path.Combine(directory.FullName, ".git")))
            {
                return directory.FullName;
            }

            directory = directory.Parent;
        }

        return null;
    }
}
