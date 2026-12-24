#!/usr/bin/env -S dotnet --

// #!/usr/bin/env dotnet run
// https://learn.microsoft.com/en-us/dotnet/core/sdk/file-based-apps
// https://learn.microsoft.com/en-us/dotnet/csharp/fundamentals/tutorials/file-based-programs
//
// Downloads every file from the publicly shared Google Drive folder that holds this repo's
// prebuilt HolisticWare.AI.{LiteRT,LiteRTLM,LLamaCPP,ONNX}* NuGet packages into the local
// NuGet feed folder (default: <repo-root>/output/, the same folder NuGet.config's "local
// project" source reads from, and that deploy-to-public-repo.cs checks/populates before
// staging samples).
//
// The folder is public ("anyone with the link"), so no API key/OAuth is used. Instead this
// scrapes the folder page the same way gdown's folder-download mode does: Drive embeds the
// folder's file listing as a JS variable, `window['_DRIVE_ivd'] = '<hex-escaped JSON>'`, on
// the plain folder HTML page -- verified live against the real folder (see
// docs/prompts/p20261222-1438-scripts-download-publish-public-repo/cloud-frontier/anthropic-claude-code/sonnet-5/r01.md).
// Each entry is `[fileId, [parentId], name, mimeType, ..., sizeBytes, ...]`.
//
// Every file here is well over Google's ~100 MB "can't scan for viruses" threshold, so a
// plain `drive.google.com/uc?export=download&id=<id>` returns an HTML interstitial instead
// of the file -- also verified live (r01.md section 3(b)). That page's form posts to
// `drive.usercontent.google.com/download` with hidden `id`/`uuid`/`confirm=t` fields; this
// re-issues that request to get the real bytes.

#:property TargetFrameworks=net11.0
#:property PublishAot=false
#:property LangVersion=latest

// problems!!
#:property ManagePackageVersionsCentrally=false
#:property ErrorLog=

#:package Figgle.Fonts@0.6.6

using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net.Http;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using Figgle.Fonts;

string folder_from_project_root = "scripts/";
string filename = "download-nuget-packages-from-google-drive.cs";
string app = folder_from_project_root + filename;

string folderUrl = "https://drive.google.com/drive/folders/1BYbIdfULAc7PTck_99NlGsG2C8Q-ZiRD?usp=sharing";
string? outputOpt = null;
string? repoRootOpt = null;
bool force = false;
bool dryRun = false;

try
{
    for (var i = 0; i < args.Length; i++)
    {
        switch (args[i])
        {
            case "--url": folderUrl = RequireValue(args, ref i); break;
            case "--output": outputOpt = RequireValue(args, ref i); break;
            case "--repo-root": repoRootOpt = RequireValue(args, ref i); break;
            case "--force": force = true; break;
            case "--dry-run": dryRun = true; break;
            case "-h":
            case "--help":
                PrintUsage();
                return 0;
            default:
                Console.Error.WriteLine($"Unknown option: {args[i]}");
                PrintUsage();
                return 2;
        }
    }
}
catch (ArgumentException ex)
{
    Console.Error.WriteLine(ex.Message);
    PrintUsage();
    return 2;
}

Console.WriteLine(FiggleFonts.Standard.Render("nuget pull"));
Console.WriteLine($"({app})");
Console.WriteLine();

string repoRoot = repoRootOpt is not null
    ? Path.GetFullPath(repoRootOpt)
    : Path.GetFullPath(Path.Combine(Path.GetDirectoryName(GetThisFilePath())!, ".."));

string outputDir = outputOpt switch
{
    null => Path.Combine(repoRoot, "output"),
    var o when Path.IsPathRooted(o) => o,
    var o => Path.GetFullPath(Path.Combine(repoRoot, o)),
};

Console.WriteLine($"Repo root : {repoRoot}");
Console.WriteLine($"Output dir: {outputDir}");
Console.WriteLine($"Folder URL: {folderUrl}");
if (dryRun) Console.WriteLine("Mode      : dry-run (list only, no downloads)");
Console.WriteLine();

using var http = new HttpClient();
http.DefaultRequestHeaders.UserAgent.ParseAdd("Mozilla/5.0 (compatible; HolisticWare-nuget-fetch/1.0)");
http.Timeout = TimeSpan.FromMinutes(30);

List<DriveFile> files;
try
{
    files = await ListFolderAsync(http, folderUrl);
}
catch (Exception ex)
{
    Console.Error.WriteLine($"error: failed to list the Drive folder: {ex.Message}");
    return 1;
}

if (files.Count == 0)
{
    Console.Error.WriteLine("error: no files found in the shared folder (or its page layout has changed since this was written).");
    return 1;
}

Console.WriteLine($"Found {files.Count} file(s) in the shared folder:");
foreach (var f in files)
{
    Console.WriteLine($"  {f.Name}  ({FormatBytes(f.Size)})");
}
Console.WriteLine();

// Validate every listed name before creating anything or touching the filesystem: the Drive
// folder's own listing supplies these names, and they were previously combined straight into
// a destination path with no check that the result stays inside outputDir -- a rooted name or
// one containing ".." could otherwise write (or overwrite) a file elsewhere on disk (found by
// Codex's review, see
// docs/prompts/p20261222-1438-scripts-download-publish-public-repo/cloud-frontier/github-copilot/MAI-Code-2-Flash/openai-codex/gpt-6-luna/r03-review-of-implementation.md).
string normalizedOutputDirPrefix = Path.GetFullPath(outputDir) + Path.DirectorySeparatorChar;
var invalidNames = new List<string>();
// OrdinalIgnoreCase, not Ordinal: two Drive entries differing only by case (e.g. "Foo.nupkg"
// and "foo.nupkg") are distinct here but would collide on the case-insensitive filesystems
// this writes to by default (macOS, Windows) -- one would silently overwrite the other instead
// of being caught as a duplicate (found by Codex's review, see
// docs/prompts/p20261222-1438-scripts-download-publish-public-repo/cloud-frontier/openai-codex/gpt-6-luna/r02.md).
var seenNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
var duplicateNames = new List<string>();
foreach (var f in files)
{
    bool isValid = !string.IsNullOrWhiteSpace(f.Name)
        && f.Name.IndexOfAny(new[] { '/', '\\' }) < 0
        && !Path.IsPathRooted(f.Name)
        && Path.GetFullPath(Path.Combine(outputDir, f.Name)).StartsWith(normalizedOutputDirPrefix, StringComparison.Ordinal);
    if (!isValid)
    {
        invalidNames.Add(f.Name);
        continue;
    }
    if (!seenNames.Add(f.Name))
    {
        duplicateNames.Add(f.Name);
    }
}
if (invalidNames.Count > 0 || duplicateNames.Count > 0)
{
    foreach (var n in invalidNames)
    {
        Console.Error.WriteLine($"error: refusing to use unsafe file name from the Drive listing: {n}");
    }
    foreach (var n in duplicateNames)
    {
        Console.Error.WriteLine($"error: duplicate file name in the Drive listing: {n}");
    }
    return 1;
}

if (dryRun)
{
    return 0;
}

Directory.CreateDirectory(outputDir);

int failures = 0;
foreach (var f in files)
{
    string dest = Path.Combine(outputDir, f.Name);
    // Also require IsValidNupkg, not just a size match: a same-size file that is corrupt (or an
    // HTML interstitial that happened to land on the right byte count) was previously trusted
    // and never re-fetched (found by Codex's review, same report as above).
    if (!force && File.Exists(dest) && f.Size > 0 && new FileInfo(dest).Length == f.Size && IsValidNupkg(dest))
    {
        Console.WriteLine($"skip (already present, size matches): {f.Name}");
        continue;
    }

    Console.WriteLine($"downloading: {f.Name} ({FormatBytes(f.Size)}) ...");
    // Bounded retry with a short backoff for transient network failures (found by Copilot's
    // review; see
    // docs/prompts/p20261222-1438-scripts-download-publish-public-repo/cloud-frontier/github-copilot/MAI-Code-2-Flash/r03-review-of-claude-implementation.md,
    // finding #7), and a ZIP-validity check after download so a same-size corrupt/HTML
    // response isn't silently accepted as a real package (same report, findings #2/#13) --
    // only for a file just downloaded, not the already-present fast-path skip above.
    const int maxAttempts = 3;
    bool succeeded = false;
    Exception? lastError = null;
    for (int attempt = 1; attempt <= maxAttempts && !succeeded; attempt++)
    {
        try
        {
            if (attempt > 1)
            {
                Console.WriteLine($"  retry {attempt}/{maxAttempts} for {f.Name} ...");
                await Task.Delay(TimeSpan.FromSeconds(2 * (attempt - 1)));
            }
            // Validation now happens inside DownloadFileAsync, on the temp file, before it is
            // moved into dest -- a size mismatch or invalid archive used to be detected only
            // after the temp file had already been moved into the final destination, so a
            // failed final attempt could leave a corrupt file sitting at dest (which other
            // tooling, e.g. deploy-to-public-repo.cs, would then see as "present" and trust)
            // (found by Codex's review, same report as above).
            await DownloadFileAsync(http, f, dest);
            Console.WriteLine($"  done: {dest}");
            succeeded = true;
        }
        catch (Exception ex)
        {
            lastError = ex;
        }
    }
    if (!succeeded)
    {
        Console.Error.WriteLine($"error: failed to download {f.Name} after {maxAttempts} attempt(s): {lastError?.Message}");
        failures++;
    }
}

Console.WriteLine();
Console.WriteLine(failures == 0
    ? $"All {files.Count} file(s) are present in {outputDir}."
    : $"{failures} of {files.Count} file(s) failed to download.");

return failures == 0 ? 0 : 1;

static string RequireValue(string[] a, ref int idx)
{
    if (idx + 1 >= a.Length)
    {
        throw new ArgumentException($"Missing value for option '{a[idx]}'");
    }
    idx++;
    return a[idx];
}

static string GetThisFilePath([CallerFilePath] string path = "") => path;

static string FormatBytes(long bytes)
{
    string[] units = { "B", "KB", "MB", "GB" };
    double size = bytes;
    int unit = 0;
    while (size >= 1024 && unit < units.Length - 1)
    {
        size /= 1024;
        unit++;
    }
    return $"{size:0.#} {units[unit]}";
}

// Parses the folder page's embedded `window['_DRIVE_ivd'] = '...'` listing -- the same data
// gdown's folder-download mode reads -- into a flat file list. Only handles a flat folder (no
// subfolders); that matches what was verified live for this repo's shared folder.
static async Task<List<DriveFile>> ListFolderAsync(HttpClient http, string url)
{
    string html = await http.GetStringAsync(url);

    var match = Regex.Match(html, @"_DRIVE_ivd'\]\s*=\s*'((?:[^'\\]|\\.)*)'");
    if (!match.Success)
    {
        throw new InvalidOperationException("couldn't find the folder's embedded file listing (_DRIVE_ivd) -- Drive's page layout may have changed.");
    }

    byte[] jsonBytes = UnescapeJsLiteral(match.Groups[1].Value);
    using var doc = JsonDocument.Parse(jsonBytes);

    var rootFields = doc.RootElement.EnumerateArray().ToArray();
    JsonElement entriesElement = rootFields.Length > 0 && rootFields[0].ValueKind == JsonValueKind.Array
        ? rootFields[0]
        : doc.RootElement;

    var result = new List<DriveFile>();
    foreach (var entry in entriesElement.EnumerateArray())
    {
        var fields = entry.EnumerateArray().ToArray();
        if (fields.Length < 3)
        {
            continue;
        }

        string id = fields[0].ValueKind == JsonValueKind.String ? fields[0].GetString()! : "";
        string name = fields[2].ValueKind == JsonValueKind.String ? fields[2].GetString()! : "";
        long size = fields.Length > 13 && fields[13].ValueKind == JsonValueKind.Number
            ? fields[13].GetInt64()
            : 0;

        if (!string.IsNullOrEmpty(id) && !string.IsNullOrEmpty(name))
        {
            result.Add(new DriveFile(id, name, size));
        }
    }
    return result;
}

// Drive hex-escapes every non-alphanumeric byte of this JS string literal (e.g. `\x5b` for
// '['), so unescaping byte-by-byte and decoding the whole result as UTF-8 at the end is both
// simpler and more correct than treating it as text char-by-char.
static byte[] UnescapeJsLiteral(string raw)
{
    var bytes = new List<byte>(raw.Length);
    for (int i = 0; i < raw.Length; i++)
    {
        char c = raw[i];
        if (c == '\\' && i + 1 < raw.Length)
        {
            char next = raw[i + 1];
            if (next == 'x' && i + 3 < raw.Length)
            {
                bytes.Add(Convert.ToByte(raw.Substring(i + 2, 2), 16));
                i += 3;
                continue;
            }

            switch (next)
            {
                case 'n': bytes.Add((byte)'\n'); i++; continue;
                case 'r': bytes.Add((byte)'\r'); i++; continue;
                case 't': bytes.Add((byte)'\t'); i++; continue;
                case '\\': bytes.Add((byte)'\\'); i++; continue;
                case '\'': bytes.Add((byte)'\''); i++; continue;
                case '"': bytes.Add((byte)'"'); i++; continue;
                default:
                    bytes.AddRange(Encoding.UTF8.GetBytes(new[] { next }));
                    i++;
                    continue;
            }
        }

        bytes.AddRange(Encoding.UTF8.GetBytes(new[] { c }));
    }
    return bytes.ToArray();
}

// Streams straight to a temp file next to the destination (never buffers a multi-hundred-MB
// body in memory), validates that temp file (size + nupkg-validity) BEFORE moving it into
// place, and only then renames into place -- so a bad download can never create or overwrite
// dest with corrupt content; dest is left exactly as it was (absent, or whatever previously
// valid content was already there) on failure (found by Codex's review, see
// docs/prompts/p20261222-1438-scripts-download-publish-public-repo/cloud-frontier/openai-codex/gpt-6-luna/r02.md,
// "a failed download can leave a bad file in output/").
static async Task DownloadFileAsync(HttpClient http, DriveFile f, string dest)
{
    string tmp = dest + ".part-" + Guid.NewGuid().ToString("N");
    try
    {
        string directUrl = $"https://drive.google.com/uc?export=download&id={f.Id}";
        using var resp = await http.GetAsync(directUrl, HttpCompletionOption.ResponseHeadersRead);
        resp.EnsureSuccessStatusCode();

        if (IsHtml(resp))
        {
            string html = await resp.Content.ReadAsStringAsync();
            string confirm = ExtractHidden(html, "confirm") ?? "t";
            string uuid = ExtractHidden(html, "uuid") ?? "";
            string id = ExtractHidden(html, "id") ?? f.Id;
            string confirmedUrl = $"https://drive.usercontent.google.com/download?id={id}&export=download&confirm={confirm}&uuid={uuid}";

            using var resp2 = await http.GetAsync(confirmedUrl, HttpCompletionOption.ResponseHeadersRead);
            resp2.EnsureSuccessStatusCode();
            if (IsHtml(resp2))
            {
                throw new InvalidOperationException("Drive still returned an HTML page after the confirm step (interstitial format may have changed).");
            }
            await SaveToFileAsync(resp2, tmp);
        }
        else
        {
            await SaveToFileAsync(resp, tmp);
        }

        var actual = new FileInfo(tmp).Length;
        if (f.Size > 0 && actual != f.Size)
        {
            throw new InvalidOperationException($"size mismatch: expected {f.Size}, got {actual}");
        }
        if (!IsValidNupkg(tmp))
        {
            throw new InvalidOperationException("downloaded file is not a valid .nupkg (zip) archive");
        }

        File.Move(tmp, dest, overwrite: true);
    }
    finally
    {
        if (File.Exists(tmp))
        {
            File.Delete(tmp);
        }
    }
}

// A .nupkg is a zip archive with at least one .nuspec entry; this doesn't validate the nuspec
// content/package-id/version, just that the file is a real zip containing a .nuspec rather
// than an HTML interstitial, a truncated/corrupt download that happened to land on the right
// size, or some other non-package zip (tightened from "any nonempty zip" to actually require a
// .nuspec entry, matching what this check always claimed to do -- found by Codex's review, same
// report as above).
static bool IsValidNupkg(string path)
{
    try
    {
        using var zip = ZipFile.OpenRead(path);
        return zip.Entries.Any(e => e.FullName.EndsWith(".nuspec", StringComparison.OrdinalIgnoreCase));
    }
    catch
    {
        return false;
    }
}

static bool IsHtml(HttpResponseMessage resp) =>
    resp.Content.Headers.ContentType?.MediaType?.Contains("html", StringComparison.OrdinalIgnoreCase) == true;

static string? ExtractHidden(string html, string name)
{
    var m = Regex.Match(html, $@"name=""{name}""\s+value=""([^""]*)""");
    return m.Success ? m.Groups[1].Value : null;
}

static async Task SaveToFileAsync(HttpResponseMessage resp, string path)
{
    await using var input = await resp.Content.ReadAsStreamAsync();
    await using var output = File.Create(path);
    await input.CopyToAsync(output);
}

static void PrintUsage()
{
    Console.WriteLine("""
        Usage: download-nuget-packages-from-google-drive.cs [options]

        Downloads every file from the publicly shared Google Drive folder holding this repo's
        prebuilt NuGet packages into the local NuGet feed folder (default: <repo-root>/output/).

        Options:
          --url <url>         Override the Drive folder URL (default: this repo's shared folder).
          --output <dir>      Destination folder (default: <repo-root>/output).
          --repo-root <path>  Repo root to resolve --output against (default: auto-detected).
          --force             Re-download even if a same-size file already exists.
          --dry-run           List what would be downloaded without downloading.
          -h, --help          Show this help.
        """);
}

record DriveFile(string Id, string Name, long Size);
