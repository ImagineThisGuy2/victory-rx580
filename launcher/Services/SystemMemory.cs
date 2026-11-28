using System.Diagnostics;
using System.Runtime.InteropServices;

namespace ViRuntimeLauncher.Services;

public readonly record struct MemorySnapshot(
    double TotalPhysicalGb,
    double FreePhysicalGb,
    double CommitHeadroomGb,
    double? ProcessPrivateGb,
    double? ProcessVramGb);

public static class SystemMemory
{
    private const double BytesPerGb = 1024.0 * 1024.0 * 1024.0;
    private const uint PdhFmtDouble = 0x00000200;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MemoryStatusEx
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PdhFmtCounterValue
    {
        public uint CStatus;
        public double DoubleValue;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx lpBuffer);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhOpenQueryW(string? dataSource, nint userData, out nint query);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhAddEnglishCounterW(nint query, string fullCounterPath, nint userData, out nint counter);

    [DllImport("pdh.dll")]
    private static extern uint PdhCollectQueryData(nint query);

    [DllImport("pdh.dll")]
    private static extern uint PdhGetFormattedCounterValue(nint counter, uint format, out uint type, out PdhFmtCounterValue value);

    [DllImport("pdh.dll")]
    private static extern uint PdhCloseQuery(nint query);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhExpandWildCardPathW(
        string? dataSource,
        string wildCardPath,
        char[]? expandedPathList,
        ref uint pathListLength,
        uint flags);

    public static MemorySnapshot Sample(Process? childProcess)
    {
        var status = new MemoryStatusEx { dwLength = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        double totalGb = 0;
        double freeGb = 0;
        double commitGb = 0;

        if (GlobalMemoryStatusEx(ref status))
        {
            totalGb = status.ullTotalPhys / BytesPerGb;
            freeGb = status.ullAvailPhys / BytesPerGb;
            commitGb = status.ullAvailPageFile / BytesPerGb;
        }

        double? privateGb = null;
        double? vramGb = null;

        if (childProcess is not null)
        {
            try
            {
                if (!childProcess.HasExited)
                {
                    childProcess.Refresh();
                    privateGb = childProcess.PrivateMemorySize64 / BytesPerGb;
                    vramGb = TrySampleProcessDedicatedVramGb(childProcess.Id);
                }
            }
            catch
            {
                // Child may exit between HasExited and Refresh.
            }
        }

        return new MemorySnapshot(totalGb, freeGb, commitGb, privateGb, vramGb);
    }

    private static double? TrySampleProcessDedicatedVramGb(int pid)
    {
        string wildcard = $@"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage";
        uint needed = 0;
        const uint PdhMoreData = 0x800007D2;

        uint status = PdhExpandWildCardPathW(null, wildcard, null, ref needed, 0);
        if (status != PdhMoreData || needed <= 1)
        {
            return null;
        }

        var buffer = new char[needed];
        if (PdhExpandWildCardPathW(null, wildcard, buffer, ref needed, 0) != 0)
        {
            return null;
        }

        var paths = new string(buffer).Split('\0', StringSplitOptions.RemoveEmptyEntries);
        if (paths.Length == 0)
        {
            return null;
        }

        if (PdhOpenQueryW(null, 0, out nint query) != 0)
        {
            return null;
        }

        try
        {
            var counters = new List<nint>(paths.Length);
            foreach (string path in paths)
            {
                if (PdhAddEnglishCounterW(query, path, 0, out nint counter) == 0)
                {
                    counters.Add(counter);
                }
            }

            if (counters.Count == 0 || PdhCollectQueryData(query) != 0)
            {
                return null;
            }

            double totalBytes = 0;
            bool any = false;
            foreach (nint counter in counters)
            {
                if (PdhGetFormattedCounterValue(counter, PdhFmtDouble, out _, out var val) == 0 && val.CStatus == 0)
                {
                    totalBytes += val.DoubleValue;
                    any = true;
                }
            }

            return any ? totalBytes / BytesPerGb : null;
        }
        finally
        {
            PdhCloseQuery(query);
        }
    }
}
