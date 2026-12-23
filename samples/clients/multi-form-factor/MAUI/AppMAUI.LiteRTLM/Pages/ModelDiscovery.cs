using TestUseCasesConsumers.LiteRTLM.v20261215;

namespace AppMAUI.LiteRTLM.Pages;

// "models should be in models/ folders as content, Picker is used to pick model" (see
// docs/prompts/p20261220-1007-refactoring-use-cases-snippets/p01.md item 6): a bundled
// MauiAsset cannot hold a multi-gigabyte .litertlm, so this scans two real on-device locations
// instead of literal app-package content -- a device-local "models" folder under this app's own
// AppDataDirectory (writable and discoverable on every platform, including a real Android/iOS
// device the developer has pushed a file onto), and, where the dev machine's own repo checkout
// is reachable (MacCatalyst, and a desktop/simulator process that can see it), the same
// externals/models/litertlm/ tree RepoRoot.Find already locates for the console samples (see
// Models.cs's RunAll).
internal static class ModelDiscovery
{
    public static List<(string Name, string Path)> FindLiteRtLmModels()
    {
        List<(string Name, string Path)> results = [];

        string localModelsDir = Path.Combine(FileSystem.Current.AppDataDirectory, "models");
        Directory.CreateDirectory(localModelsDir);
        AddModelsFrom(localModelsDir, results);

        string? repoRoot = RepoRoot.Find(AppContext.BaseDirectory);
        if (repoRoot is not null)
        {
            AddModelsFrom(Path.Combine(repoRoot, "externals/models/litertlm"), results);
        }

        results.Sort((a, b) => string.CompareOrdinal(a.Name, b.Name));
        return results;
    }

    private static void AddModelsFrom(string directory, List<(string Name, string Path)> results)
    {
        if (!Directory.Exists(directory))
        {
            return;
        }

        foreach (string path in Directory.GetFiles(directory, "*.litertlm", SearchOption.AllDirectories))
        {
            results.Add((Path.GetFileName(path), path));
        }
    }
}
