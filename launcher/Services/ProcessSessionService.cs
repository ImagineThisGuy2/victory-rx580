using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using ViRuntimeLauncher.Models;

namespace ViRuntimeLauncher.Services;

public sealed record SessionStatusEvent(
    string? Headline,
    double? Fps,
    double? FrameTimeMs,
    int? PipelinesBeingMade,
    int? CachedShadersCount,
    int? WarmDoneCount,
    int? WarmTotalCount,
    int? WarmBadDelta,
    string? WarmProgressLine,
    int? ExitCode,
    string? WatchdogReason,
    double? ShaderProgressPercent = null);

public sealed partial class ProcessSessionService : IDisposable
{
    private Process? _process;
    private CancellationTokenSource? _cts;
    private StreamWriter? _logWriter;
    private readonly object _sync = new();

    public bool IsRunning => _process is { HasExited: false };
    public Process? ActiveProcess => _process;

    public int CountExternalVictoryProcesses()
    {
        int? ownPid = null;
        lock (_sync)
        {
            if (_process is { HasExited: false } p)
            {
                ownPid = p.Id;
            }
        }

        int count = 0;
        Process[] procs = [];
        try
        {
            procs = Process.GetProcessesByName("victory");
            foreach (var proc in procs)
            {
                if (ownPid is null || proc.Id != ownPid.Value)
                {
                    count++;
                }
            }
        }
        catch
        {
            // Ignore transient process enumeration errors.
        }
        finally
        {
            foreach (var proc in procs)
            {
                proc.Dispose();
            }
        }

        return count;
    }

    public event Action<string>? OutputLineReceived;
    public event Action<SessionStatusEvent>? StatusParsed;
    public event Action<MemorySnapshot>? MemorySampled;
    public event Action<int, string?>? SessionEnded;

    [GeneratedRegex(@"(?<fps>\d+(?:\.\d+)?)\s+fps,\s+(?<ms>\d+(?:\.\d+)?)\s+ms/frame", RegexOptions.IgnoreCase)]
    private static partial Regex FpsLineRegex();

    [GeneratedRegex(@"\((?<making>\d+)\s+being made\)", RegexOptions.IgnoreCase)]
    private static partial Regex BeingMadeRegex();

    [GeneratedRegex(@"(?<count>\d[\d,]*)\s+shaders in the cache", RegexOptions.IgnoreCase)]
    private static partial Regex ShadersCacheRegex();

    // main-fps `translate --cache` progress (stderr): "<file>: 1200 of 25000 containers (4%), 60 s"
    [GeneratedRegex(@"(?<file>[^\\/]+?):\s+(?<done>\d+)\s+of\s+(?<total>\d+)\s+containers\s+\((?<pct>\d+)%\)", RegexOptions.IgnoreCase)]
    private static partial Regex TranslateProgressRegex();

    [GeneratedRegex(@"(?<known>\d+)\s+pipelines known,\s+(?<before>\d+)\s+made before.*?,\s+(?<bad>\d+)\s+bad;\s+(?<todo>\d+)\s+to make", RegexOptions.IgnoreCase)]
    private static partial Regex WarmHeaderRegex();

    [GeneratedRegex(@"^(?<done>\d+)\s+of\s+(?<total>\d+),\s+(?<secs>\d+)\s+s$", RegexOptions.IgnoreCase)]
    private static partial Regex WarmProgressRegex();

    [GeneratedRegex(@"^pipeline\s+\d+\s+[0-9a-fA-F]+:\s+(?<why>.+)$", RegexOptions.IgnoreCase)]
    private static partial Regex WarmBadLineRegex();

    [GeneratedRegex(@"^(?<made>\d+)\s+made in\s+(?<secs>\d+)\s+s\s+\((?<refused>\d+)\s+have no host pipeline,\s+(?<crashed>\d+)\s+ended their process\)", RegexOptions.IgnoreCase)]
    private static partial Regex WarmFinishedRegex();

    public void Start(LaunchPlan plan)
    {
        lock (_sync)
        {
            if (IsRunning)
            {
                throw new InvalidOperationException("A runtime session is already active.");
            }

            EnsureAgilitySdkBesideExe(plan.ExecutablePath);
            Directory.CreateDirectory(plan.LogDirectory);

            _logWriter = new StreamWriter(plan.LogFilePath, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false))
            {
                AutoFlush = true,
            };

            var psi = new ProcessStartInfo
            {
                FileName = plan.ExecutablePath,
                WorkingDirectory = plan.WorkingDirectory,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                // Output goes to the log file; never show an empty console window.
                CreateNoWindow = true,
            };

            // Clear inherited VICTORY_* vars so only the launch plan applies.
            var toRemove = psi.Environment.Keys
                .Where(k => k.StartsWith("VICTORY_", StringComparison.OrdinalIgnoreCase))
                .ToList();
            foreach (string key in toRemove)
            {
                psi.Environment.Remove(key);
            }

            foreach (var (key, value) in plan.EnvironmentVariables)
            {
                psi.Environment[key] = value;
            }

            foreach (string arg in plan.Arguments)
            {
                psi.ArgumentList.Add(arg);
            }

            var process = new Process
            {
                StartInfo = psi,
                EnableRaisingEvents = true,
            };

            _cts = new CancellationTokenSource();
            string? watchdogReason = null;

            process.OutputDataReceived += (_, e) => HandleOutputLine(e.Data);
            process.ErrorDataReceived += (_, e) => HandleOutputLine(e.Data);
            process.Exited += (_, _) =>
            {
                int code = -1;
                try { code = process.ExitCode; } catch { }
                CleanupResources();
                SessionEnded?.Invoke(code, watchdogReason);
            };

            if (!process.Start())
            {
                CleanupResources();
                throw new InvalidOperationException($"Failed to start {plan.ExecutablePath}.");
            }

            if (plan.LowPriority)
            {
                try { process.PriorityClass = ProcessPriorityClass.Idle; } catch { }
            }

            _process = process;
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            var token = _cts.Token;
            _ = Task.Run(async () =>
            {
                var delay = plan.LowPriority ? TimeSpan.FromSeconds(5) : TimeSpan.FromSeconds(2);
                while (!token.IsCancellationRequested && !process.HasExited)
                {
                    var sample = SystemMemory.Sample(process);
                    MemorySampled?.Invoke(sample);

                    bool privExceeded = sample.ProcessPrivateGb is double privVal && privVal > plan.Watchdog.MaxPrivateGb;
                    bool freeLow = sample.FreePhysicalGb < plan.Watchdog.MinFreeRamGb;
                    bool commitLow = sample.CommitHeadroomGb < plan.Watchdog.MinCommitHeadroomGb;
                    if (privExceeded || freeLow || commitLow)
                    {
                        string privText = sample.ProcessPrivateGb is double p
                            ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{p:0.00} GB")
                            : "--";
                        watchdogReason = string.Create(
                            System.Globalization.CultureInfo.InvariantCulture,
                            $"RAM watchdog terminated process (private {privText}, free {sample.FreePhysicalGb:0.00} GB, commit {sample.CommitHeadroomGb:0.00} GB)");
                        OutputLineReceived?.Invoke($"[WATCHDOG] {watchdogReason}");
                        try { process.Kill(entireProcessTree: true); } catch { }
                        break;
                    }

                    try { await Task.Delay(delay, token); } catch (TaskCanceledException) { break; }
                }
            }, token);
        }
    }

    public void Stop()
    {
        lock (_sync)
        {
            if (_process is { HasExited: false } p)
            {
                try { p.Kill(entireProcessTree: true); } catch { }
            }
        }
    }

    private void HandleOutputLine(string? line)
    {
        if (line is null)
        {
            return;
        }

        try { _logWriter?.WriteLine(line); } catch { }
        OutputLineReceived?.Invoke(line);

        var fpsMatch = FpsLineRegex().Match(line);
        var makingMatch = BeingMadeRegex().Match(line);
        var cacheMatch = ShadersCacheRegex().Match(line);
        var warmHeaderMatch = WarmHeaderRegex().Match(line.Trim());
        var warmProgressMatch = WarmProgressRegex().Match(line.Trim());
        var warmBadMatch = WarmBadLineRegex().Match(line.Trim());
        var warmFinishedMatch = WarmFinishedRegex().Match(line.Trim());
        var translateMatch = TranslateProgressRegex().Match(line);

        if (fpsMatch.Success || makingMatch.Success || cacheMatch.Success ||
            warmHeaderMatch.Success || warmProgressMatch.Success || warmBadMatch.Success || warmFinishedMatch.Success || translateMatch.Success ||
            line.Contains("device removed", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("crashed", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("panicked", StringComparison.OrdinalIgnoreCase))
        {
            double? fps = fpsMatch.Success && double.TryParse(fpsMatch.Groups["fps"].Value, System.Globalization.CultureInfo.InvariantCulture, out double f) ? f : null;
            double? ms = fpsMatch.Success && double.TryParse(fpsMatch.Groups["ms"].Value, System.Globalization.CultureInfo.InvariantCulture, out double m) ? m : null;
            int? making = makingMatch.Success && int.TryParse(makingMatch.Groups["making"].Value, out int mk) ? mk : null;
            int? cached = cacheMatch.Success && int.TryParse(cacheMatch.Groups["count"].Value.Replace(",", string.Empty), out int cc) ? cc : null;

            int? warmDone = null;
            int? warmTotal = null;
            int? warmBadDelta = null;
            string? warmProgressLine = null;

            if (warmHeaderMatch.Success)
            {
                if (int.TryParse(warmHeaderMatch.Groups["todo"].Value, out int todo))
                {
                    warmTotal = todo;
                    warmDone = 0;
                }
                warmProgressLine = line.Trim();
            }
            else if (warmProgressMatch.Success)
            {
                if (int.TryParse(warmProgressMatch.Groups["done"].Value, out int d))
                {
                    warmDone = d;
                }
                if (int.TryParse(warmProgressMatch.Groups["total"].Value, out int t))
                {
                    warmTotal = t;
                }
                warmProgressLine = line.Trim();
            }
            else if (warmBadMatch.Success)
            {
                warmBadDelta = 1;
                warmProgressLine = line.Trim();
            }
            else if (warmFinishedMatch.Success)
            {
                if (int.TryParse(warmFinishedMatch.Groups["made"].Value, out int made))
                {
                    warmDone = made;
                    warmTotal = made;
                }
                warmProgressLine = line.Trim();
            }

            double? shaderPct = null;
            string? headline = null;
            if (translateMatch.Success && int.TryParse(translateMatch.Groups["pct"].Value, out int pct))
            {
                shaderPct = pct;
                headline = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"Step 1 · {translateMatch.Groups["file"].Value} {translateMatch.Groups["done"].Value} / {translateMatch.Groups["total"].Value} ({pct}%)");
            }
            else if (fps is not null)
            {
                headline = making is > 0
                    ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"Running · {fps:0.0} fps ({ms:0.0} ms) · {making} pipelines building")
                    : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"Running · {fps:0.0} fps ({ms:0.0} ms)");
            }
            else if (cached is not null)
            {
                headline = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"Step 1/2 · {cached:N0} shaders in cache");
            }
            else if (warmDone is not null && warmTotal is > 0)
            {
                headline = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"Step 2/2 · {warmDone:N0} / {warmTotal:N0} pipelines warmed");
            }
            else if (line.Contains("device removed", StringComparison.OrdinalIgnoreCase))
            {
                headline = "GPU device removed (check run.log)";
            }

            StatusParsed?.Invoke(new SessionStatusEvent(
                headline,
                fps,
                ms,
                making,
                cached,
                warmDone,
                warmTotal,
                warmBadDelta,
                warmProgressLine,
                null,
                null,
                shaderPct));
        }
    }

    private static void EnsureAgilitySdkBesideExe(string exePath)
    {
        string? exeDir = Path.GetDirectoryName(exePath);
        if (string.IsNullOrEmpty(exeDir))
        {
            return;
        }

        string targetD3d12 = Path.Combine(exeDir, "D3D12");
        if (File.Exists(Path.Combine(targetD3d12, "D3D12Core.dll")))
        {
            return;
        }

        string rpfRoot = RuntimeBuilds.RpfViewerRoot;
        string[] sources =
        [
            Path.Combine(rpfRoot, "devtools", "ext", "victory", "target", "diag-main", "D3D12"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "XCL", "D3D12"),
        ];

        foreach (string src in sources)
        {
            if (!File.Exists(Path.Combine(src, "D3D12Core.dll")))
            {
                continue;
            }

            Directory.CreateDirectory(targetD3d12);
            foreach (string file in Directory.EnumerateFiles(src))
            {
                File.Copy(file, Path.Combine(targetD3d12, Path.GetFileName(file)), overwrite: true);
            }
            break;
        }
    }

    private void CleanupResources()
    {
        lock (_sync)
        {
            try { _cts?.Cancel(); } catch { }
            _cts?.Dispose();
            _cts = null;

            try { _logWriter?.Dispose(); } catch { }
            _logWriter = null;

            _process?.Dispose();
            _process = null;
        }
    }

    public void Dispose()
    {
        Stop();
        CleanupResources();
    }
}
