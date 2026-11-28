using System.Windows;
using ViRuntimeLauncher.Models;

namespace ViRuntimeLauncher;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);

        string? screenshotPath = null;
        bool triggerDryRun = false;
        bool triggerWarmDryRun = false;
        bool showAbout = false;
        LauncherViewMode? viewOverride = null;

        for (int i = 0; i < e.Args.Length; i++)
        {
            if (string.Equals(e.Args[i], "--screenshot", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                screenshotPath = e.Args[++i];
            }
            else if (string.Equals(e.Args[i], "--view", StringComparison.OrdinalIgnoreCase) && i + 1 < e.Args.Length)
            {
                string mode = e.Args[++i];
                if (string.Equals(mode, "basic", StringComparison.OrdinalIgnoreCase))
                {
                    viewOverride = LauncherViewMode.Basic;
                }
                else if (string.Equals(mode, "advanced", StringComparison.OrdinalIgnoreCase))
                {
                    viewOverride = LauncherViewMode.Advanced;
                }
            }
            else if (string.Equals(e.Args[i], "--dry-run", StringComparison.OrdinalIgnoreCase))
            {
                triggerDryRun = true;
            }
            else if (string.Equals(e.Args[i], "--warm-dry-run", StringComparison.OrdinalIgnoreCase))
            {
                triggerWarmDryRun = true;
            }
            else if (string.Equals(e.Args[i], "--about", StringComparison.OrdinalIgnoreCase))
            {
                showAbout = true;
            }
        }

        var window = new MainWindow(screenshotPath, viewOverride, triggerDryRun, triggerWarmDryRun, showAbout);
        MainWindow = window;
        window.Show();
    }
}
