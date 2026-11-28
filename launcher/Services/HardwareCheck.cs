using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace ViRuntimeLauncher.Services;

public enum CheckLevel
{
    Ok,
    Info,
    Warn,
    Block,
}

/// One line of the hardware panel: label, value and how good it is.
public sealed record HardwareItem(string Label, string Value, CheckLevel Level, string Hint);

public sealed record HardwareReport(IReadOnlyList<HardwareItem> Items)
{
    public bool Blocks => Items.Any(i => i.Level == CheckLevel.Block);

    public CheckLevel Worst => Items.Count == 0 ? CheckLevel.Ok : Items.Max(i => i.Level);
}

/// Checks the PC against what the RX 580 build needs, without starting the game:
/// CPU (AVX2), RAM, the GPU the game will use (adapter 0, like D3D12CreateDevice(None)),
/// its VRAM, mesh shader support, and a monitor plugged into the integrated GPU.
public static class HardwareCheck
{
    private const double Gb = 1024.0 * 1024.0 * 1024.0;

    public static HardwareReport Run()
    {
        var items = new List<HardwareItem>();

        // CPU
        items.Add(Avx2.IsSupported
            ? new HardwareItem("CPU", $"{Environment.ProcessorCount} threads · AVX2", CheckLevel.Ok, "The runtime needs AVX2.")
            : new HardwareItem("CPU", "No AVX2", CheckLevel.Block, "This CPU lacks AVX2, which the runtime requires. The game cannot start."));

        // RAM
        double ram = SystemMemory.Sample(null).TotalPhysicalGb;
        items.Add(ram >= 23.5
            ? new HardwareItem("RAM", $"{ram:0} GB", CheckLevel.Ok, "The city needs about 20-24 GB.")
            : new HardwareItem("RAM", $"{ram:0} GB", CheckLevel.Warn,
                "The city needs about 20-24 GB of RAM. With less, the memory guard may close the game. Keep the page file on."));

        // GPU
        List<Adapter> adapters;
        try
        {
            adapters = Dxgi.Adapters();
        }
        catch
        {
            adapters = [];
        }

        if (adapters.Count == 0)
        {
            items.Add(new HardwareItem("GPU", "Not detected", CheckLevel.Warn, "No Direct3D 12 GPU was found."));
            return new HardwareReport(items);
        }

        Adapter gpu = adapters[0];
        double vram = gpu.DedicatedBytes / Gb;
        bool integrated = gpu.DedicatedBytes < 1.0 * Gb;
        bool otherDiscrete = adapters.Skip(1).Any(a => a.DedicatedBytes >= 1.0 * Gb);
        string name = Shorten(gpu.Name);

        if (integrated && otherDiscrete)
        {
            items.Add(new HardwareItem("GPU", $"{name} (integrated)", CheckLevel.Warn,
                $"The game will use the integrated GPU. Plug the monitor into {Shorten(adapters.First(a => a.DedicatedBytes >= 1.0 * Gb).Name)}."));
        }
        else
        {
            items.Add(new HardwareItem("GPU", name, CheckLevel.Ok, gpu.Name));
        }

        items.Add(vram >= 7.5
            ? new HardwareItem("VRAM", $"{vram:0} GB", CheckLevel.Ok, "8 GB is the tested size.")
            : new HardwareItem("VRAM", $"{vram:0.#} GB", CheckLevel.Warn, "Tested with 8 GB. With less, textures and the city may not fit."));

        int meshTier = D3D12.MeshShaderTier(gpu.Pointer);
        items.Add(meshTier switch
        {
            > 0 => new HardwareItem("Mesh", "Supported", CheckLevel.Info,
                "Your GPU has mesh shaders. VIctory or a fork tuned for your GPU will likely run better than this RX 580 build."),
            0 => new HardwareItem("Mesh", "Fallback", CheckLevel.Ok,
                "No mesh shaders: this build emulates them. This is what it is made for."),
            _ => new HardwareItem("Mesh", "Unknown", CheckLevel.Warn, "Direct3D 12 could not be started on this GPU."),
        });

        foreach (var a in adapters)
        {
            Marshal.Release(a.Pointer);
        }

        return new HardwareReport(items);
    }

    private static string Shorten(string name) =>
        name.Replace("AMD ", "", StringComparison.OrdinalIgnoreCase)
            .Replace("NVIDIA ", "", StringComparison.OrdinalIgnoreCase)
            .Replace("(TM)", "", StringComparison.OrdinalIgnoreCase)
            .Replace("Series", "", StringComparison.OrdinalIgnoreCase)
            .Trim();

    private sealed record Adapter(nint Pointer, string Name, ulong DedicatedBytes);

    private static unsafe class Dxgi
    {
        [StructLayout(LayoutKind.Sequential)]
        private struct AdapterDesc1
        {
            public fixed char Description[128];
            public uint VendorId;
            public uint DeviceId;
            public uint SubSysId;
            public uint Revision;
            public nuint DedicatedVideoMemory;
            public nuint DedicatedSystemMemory;
            public nuint SharedSystemMemory;
            public uint LuidLow;
            public int LuidHigh;
            public uint Flags;
        }

        [DllImport("dxgi.dll")]
        private static extern int CreateDXGIFactory1(in Guid riid, out nint factory);

        private static readonly Guid IidFactory1 = new("770aae78-f26f-4dba-a829-253c83d1b387");

        /// Hardware adapters in DXGI order (adapter 0 = the default one). Caller releases Pointer.
        public static List<Adapter> Adapters()
        {
            var list = new List<Adapter>();
            if (CreateDXGIFactory1(IidFactory1, out nint factory) < 0 || factory == 0)
            {
                return list;
            }

            try
            {
                var vt = *(nint**)factory;
                var enumAdapters1 = (delegate* unmanaged[Stdcall]<nint, uint, nint*, int>)vt[12];
                for (uint i = 0; ; i++)
                {
                    nint adapter;
                    if (enumAdapters1(factory, i, &adapter) < 0 || adapter == 0)
                    {
                        break;
                    }

                    var avt = *(nint**)adapter;
                    var getDesc1 = (delegate* unmanaged[Stdcall]<nint, AdapterDesc1*, int>)avt[10];
                    AdapterDesc1 desc;
                    if (getDesc1(adapter, &desc) < 0 || (desc.Flags & 2) != 0) // 2 = software adapter
                    {
                        Marshal.Release(adapter);
                        continue;
                    }

                    string name = new string(desc.Description).TrimEnd('\0');
                    list.Add(new Adapter(adapter, name, desc.DedicatedVideoMemory));
                }
            }
            finally
            {
                Marshal.Release(factory);
            }

            return list;
        }
    }

    private static unsafe class D3D12
    {
        [DllImport("d3d12.dll")]
        private static extern int D3D12CreateDevice(nint adapter, int minimumFeatureLevel, in Guid riid, out nint device);

        private static readonly Guid IidDevice = new("189819f1-1db6-4b57-be54-1821339b85f7");
        private const int FeatureLevel11_0 = 0xb000;
        private const int FeatureOptions7 = 32;

        /// D3D12_MESH_SHADER_TIER of the adapter: 0 = none, &gt;0 = supported, -1 = no device.
        public static int MeshShaderTier(nint adapter)
        {
            try
            {
                if (D3D12CreateDevice(adapter, FeatureLevel11_0, IidDevice, out nint device) < 0 || device == 0)
                {
                    return -1;
                }

                try
                {
                    var vt = *(nint**)device;
                    var checkFeatureSupport = (delegate* unmanaged[Stdcall]<nint, int, void*, uint, int>)vt[13];
                    int* options7 = stackalloc int[2]; // MeshShaderTier, SamplerFeedbackTier
                    options7[0] = 0;
                    options7[1] = 0;
                    return checkFeatureSupport(device, FeatureOptions7, options7, 8) < 0 ? 0 : options7[0];
                }
                finally
                {
                    Marshal.Release(device);
                }
            }
            catch
            {
                return -1;
            }
        }
    }
}
