using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ViRuntimeLauncher.Models;

public enum BuildProfileId
{
    Rx580Av,
    Rx580Main,
}

public enum LauncherViewMode
{
    Basic,
    Advanced,
}

public enum QualityPreset
{
    Balanced,
    Performance,
}

public enum FsrMode
{
    Off,
    Performance,
    UltraPerformance,
}

public sealed class LauncherSettings
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter() },
    };

    public string GameFolder { get; set; } = string.Empty;
    public LauncherViewMode ViewMode { get; set; } = LauncherViewMode.Basic;
    public QualityPreset BasicQuality { get; set; } = QualityPreset.Balanced;
    public BuildProfileId SelectedBuild { get; set; } = BuildProfileId.Rx580Main;
    public bool SeriesSProfile { get; set; } = true;
    public bool AudioOff { get; set; } = false;
    public FsrMode Fsr { get; set; } = FsrMode.Off;
    public bool FrameGeneration { get; set; } = false;
    public bool CardCopiesAllBuffers { get; set; } = false;

    public static string SettingsPath =>
        Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "OldWolf",
            "settings.json");

    private static string LegacySettingsPath =>
        Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "RpfViewer",
            "launcher",
            "settings.json");

    private static void MigrateLegacySettingsIfNeeded()
    {
        try
        {
            if (File.Exists(SettingsPath) || !File.Exists(LegacySettingsPath))
            {
                return;
            }

            string? dir = Path.GetDirectoryName(SettingsPath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            File.Copy(LegacySettingsPath, SettingsPath, overwrite: false);
        }
        catch
        {
            // Non-fatal: Load() will fall back to defaults if migration cannot copy.
        }
    }

    public static LauncherSettings Load()
    {
        MigrateLegacySettingsIfNeeded();

        try
        {
            if (File.Exists(SettingsPath))
            {
                string json = File.ReadAllText(SettingsPath);
                var loaded = JsonSerializer.Deserialize<LauncherSettings>(json, JsonOptions);
                if (loaded is not null)
                {
                    return loaded;
                }
            }
        }
        catch
        {
            // Fall through to defaults on malformed or unreadable settings file.
        }

        var defaults = new LauncherSettings();
        return defaults;
    }

    public void Save()
    {
        try
        {
            string? dir = Path.GetDirectoryName(SettingsPath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            string json = JsonSerializer.Serialize(this, JsonOptions);
            File.WriteAllText(SettingsPath, json);
        }
        catch
        {
            // Non-fatal; launcher stays usable even if disk write fails.
        }
    }
}
