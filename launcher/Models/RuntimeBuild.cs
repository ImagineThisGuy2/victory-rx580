using System.Globalization;
using System.IO;

namespace ViRuntimeLauncher.Models;

public sealed record RuntimeBuildInfo(
    BuildProfileId Id,
    string DisplayName,
    string BadgeText,
    string Description,
    string ExePath,
    string WorkingDirectory,
    string CacheDirectory,
    bool Exists,
    DateTime? LastModifiedLocal,
    long? SizeBytes)
{
    public string DateSummary =>
        Exists && LastModifiedLocal is DateTime dt
            ? string.Create(CultureInfo.InvariantCulture, $"Built {dt:yyyy-MM-dd HH:mm}  ·  {(SizeBytes ?? 0) / (1024.0 * 1024.0):0.0} MB")
            : "Executable not found";
}

public static class RuntimeBuilds
{
    public static string RpfViewerRoot =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "RpfViewer");

    public static string VictoryLocalRoot =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "victory");

    /// Folder of OldWolf.exe. A release package keeps the runtime next to it:
    /// victory\victory.exe (+ victory\D3D12\), rx580\amd_skip.txt, rx580\live.txt, fidelityfx\.
    public static string LauncherDir => AppContext.BaseDirectory;

    public static string PortableExe => Path.Combine(LauncherDir, "victory", "victory.exe");

    public static bool IsPortable => File.Exists(PortableExe);

    /// Logs and caches of a release package (never inside the game folder).
    public static string OldWolfRoot =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OldWolf");

    public static string LogsRoot =>
        IsPortable ? Path.Combine(OldWolfRoot, "logs") : Path.Combine(RpfViewerRoot, "boot");

    /// A support file shipped in rx580\ next to the launcher, else the developer's boot\ copy.
    public static string? SupportFile(string packagedName, string devName)
    {
        string packaged = Path.Combine(LauncherDir, "rx580", packagedName);
        if (File.Exists(packaged))
        {
            return packaged;
        }

        string dev = Path.Combine(RpfViewerRoot, "boot", devName);
        return File.Exists(dev) ? dev : null;
    }

    public static string? FidelityFxDir()
    {
        foreach (string dir in new[] { Path.Combine(LauncherDir, "fidelityfx"), Path.Combine(RpfViewerRoot, "fidelityfx") })
        {
            if (File.Exists(Path.Combine(dir, "amd_fidelityfx_upscaler_dx12.dll")))
            {
                return dir;
            }
        }

        return null;
    }

    public static RuntimeBuildInfo Inspect(BuildProfileId id)
    {
        string devtools = Path.Combine(RpfViewerRoot, "devtools", "ext");

        return id switch
        {
            BuildProfileId.Rx580Av => Make(
                id,
                "rx580-av",
                "New · Experimental",
                "avatarmanz / CGBJ async renderer with RX 580 mesh fallback",
                Path.Combine(devtools, "victory-rx580av", "target", "release", "victory.exe"),
                Path.Combine(devtools, "victory-rx580av"),
                Path.Combine(VictoryLocalRoot, "cache-av")),

            BuildProfileId.Rx580Main => IsPortable
                ? Make(
                    id,
                    "rx580-main-fps",
                    "Stable",
                    "RX 580 mesh-fallback build (packaged)",
                    PortableExe,
                    Path.Combine(LauncherDir, "victory"),
                    Path.Combine(OldWolfRoot, "cache"))
                : Make(
                    id,
                    "rx580-main-fps",
                    "Stable",
                    "RX 580 mesh-fallback build (main-fps)",
                    Path.Combine(devtools, "victory", "target", "main-fps", "victory.exe"),
                    Path.Combine(devtools, "victory"),
                    Path.Combine(VictoryLocalRoot, "cache")),

            _ => throw new ArgumentOutOfRangeException(nameof(id)),
        };
    }

    private static RuntimeBuildInfo Make(
        BuildProfileId id,
        string displayName,
        string badgeText,
        string description,
        string exePath,
        string workDir,
        string cacheDir)
    {
        bool exists = File.Exists(exePath);
        DateTime? modified = null;
        long? size = null;
        if (exists)
        {
            var fi = new FileInfo(exePath);
            modified = fi.LastWriteTime;
            size = fi.Length;
        }

        return new RuntimeBuildInfo(id, displayName, badgeText, description, exePath, workDir, cacheDir, exists, modified, size);
    }

    public static (int ShaderFiles, string Summary) InspectShaderCache(string cacheDir)
    {
        string shadersDir = Path.Combine(cacheDir, "shaders");
        if (!Directory.Exists(shadersDir))
        {
            return (0, "Not prepared yet");
        }

        try
        {
            int count = Directory.EnumerateFiles(shadersDir, "*", SearchOption.AllDirectories).Count();
            return count > 0
                ? (count, string.Create(CultureInfo.InvariantCulture, $"{count:N0} cached shader files"))
                : (0, "Cache folder empty");
        }
        catch
        {
            return (0, "Cache present");
        }
    }

    public static PipelineCacheInfo InspectPipelineCache(string cacheDir)
    {
        string pipelinesDir = Path.Combine(cacheDir, "pipelines");
        string knownPath = Path.Combine(pipelinesDir, "known-pipelines.bin");
        bool hasKnown = File.Exists(knownPath);
        int badCount = CountUniqueKeys(Path.Combine(pipelinesDir, "warm-bad.txt"));
        int doneCount = CountNonEmptyLines(Path.Combine(pipelinesDir, "warm-done.txt"));
        int earlyCount = CountNonEmptyLines(Path.Combine(pipelinesDir, "early-pipelines.txt"));
        int knownTotal = ReadKnownTotalFromLatestWarmLog(cacheDir);
        if (knownTotal <= 0)
        {
            knownTotal = earlyCount;
        }
        else if (doneCount + badCount > knownTotal)
        {
            knownTotal = doneCount + badCount;
        }

        double? progressPercent = hasKnown && knownTotal > 0 && (doneCount > 0 || badCount > 0)
            ? Math.Clamp((doneCount + badCount) * 100.0 / knownTotal, 0.0, 100.0)
            : null;

        string summary;
        if (!hasKnown)
        {
            summary = "Play once to record effects, then prepare again";
        }
        else if (knownTotal > 0 && doneCount > 0)
        {
            summary = string.Create(
                CultureInfo.InvariantCulture,
                $"{doneCount:N0} / {knownTotal:N0} ({progressPercent ?? 0:0.0}%)  ·  skipped: {badCount:N0} unstable effects");
        }
        else if (doneCount > 0)
        {
            summary = string.Create(
                CultureInfo.InvariantCulture,
                $"{doneCount:N0} warmed  ·  skipped: {badCount:N0} unstable effects");
        }
        else
        {
            summary = string.Create(
                CultureInfo.InvariantCulture,
                $"Ready to warm  ·  skipped: {badCount:N0} unstable effects");
        }

        return new PipelineCacheInfo(hasKnown, doneCount, badCount, knownTotal, progressPercent, summary);
    }

    private static int ReadKnownTotalFromLatestWarmLog(string cacheDir)
    {
        try
        {
            string bootDir = LogsRoot;
            if (!Directory.Exists(bootDir))
            {
                return 0;
            }

            bool isAv = cacheDir.EndsWith("cache-av", StringComparison.OrdinalIgnoreCase);
            string pattern = isAv ? "pipewarm_av_*.log" : "pipewarm_main_*.log";
            var latest = Directory.EnumerateFiles(bootDir, pattern)
                .Select(p => new FileInfo(p))
                .OrderByDescending(f => f.LastWriteTimeUtc)
                .FirstOrDefault();
            if (latest is null)
            {
                return 0;
            }

            using var fs = new FileStream(latest.FullName, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var sr = new StreamReader(fs);
            for (int i = 0; i < 4; i++)
            {
                string? line = sr.ReadLine();
                if (line is null)
                {
                    break;
                }

                int idx = line.IndexOf(" pipelines known", StringComparison.OrdinalIgnoreCase);
                if (idx > 0 && int.TryParse(line[..idx].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int total))
                {
                    return total;
                }
            }

            return 0;
        }
        catch
        {
            return 0;
        }
    }

    private static int CountUniqueKeys(string path)
    {
        if (!File.Exists(path))
        {
            return 0;
        }

        try
        {
            var keys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var sr = new StreamReader(fs);
            while (sr.ReadLine() is string line)
            {
                string trimmed = line.Trim();
                if (trimmed.Length == 0)
                {
                    continue;
                }

                int sp = trimmed.IndexOf(' ');
                string key = sp > 0 ? trimmed[..sp] : trimmed;
                if (key.Length > 0)
                {
                    keys.Add(key);
                }
            }

            return keys.Count;
        }
        catch
        {
            return 0;
        }
    }

    private static int CountNonEmptyLines(string path)
    {
        if (!File.Exists(path))
        {
            return 0;
        }

        try
        {
            int count = 0;
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var sr = new StreamReader(fs);
            while (sr.ReadLine() is string line)
            {
                if (!string.IsNullOrWhiteSpace(line))
                {
                    count++;
                }
            }

            return count;
        }
        catch
        {
            return 0;
        }
    }
}

public sealed record PipelineCacheInfo(
    bool HasKnownPipelines,
    int WarmDoneCount,
    int WarmBadCount,
    int KnownTotalCount,
    double? ProgressPercent,
    string StatusSummary);
