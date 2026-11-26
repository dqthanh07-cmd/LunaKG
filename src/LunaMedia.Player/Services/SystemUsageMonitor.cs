using System.Runtime.InteropServices;

namespace LunaMedia.Player.Services;

/// <summary>
/// Một lần đo mức sử dụng tài nguyên. Giá trị null nghĩa là không đọc được trên máy này.
/// </summary>
public readonly record struct SystemUsageSnapshot(
    double? CpuPercent,
    double? RamPercent,
    double RamUsedGb,
    double RamTotalGb,
    double? GpuPercent);

/// <summary>
/// Đo % CPU, RAM và GPU toàn hệ thống bằng API Windows có sẵn (không thêm dependency):
/// - CPU: GetSystemTimes (chênh lệch idle / kernel + user giữa 2 lần đo).
/// - RAM: GlobalMemoryStatusEx.
/// - GPU: bộ đếm PDH "\GPU Engine(*)\Utilization Percentage", cộng theo từng loại engine của từng GPU
///   rồi lấy giá trị lớn nhất (cùng cách Task Manager hiển thị % GPU). Không có bộ đếm thì trả null.
/// Chạy vòng lấy mẫu trên luồng nền qua <see cref="RunAsync"/>; không dùng trên luồng giao diện.
/// </summary>
public sealed class SystemUsageMonitor : IDisposable
{
    private const uint PdhFmtDouble = 0x00000200;
    private const uint PdhMoreData = 0x800007D2;
    private const uint PdhCstatusValidData = 0x00000000;
    private const uint PdhCstatusNewData = 0x00000001;

    private IntPtr _pdhQuery;
    private IntPtr _gpuCounter;
    private bool _gpuAvailable;

    private ulong _prevIdle;
    private ulong _prevKernel;
    private ulong _prevUser;
    private bool _hasPrevCpu;
    private bool _disposed;
    private readonly object _sync = new();

    public SystemUsageMonitor()
    {
        try
        {
            if (PdhOpenQuery(null, IntPtr.Zero, out _pdhQuery) == 0 &&
                PdhAddEnglishCounter(_pdhQuery, @"\GPU Engine(*)\Utilization Percentage", IntPtr.Zero, out _gpuCounter) == 0)
            {
                // Bộ đếm dạng tỉ lệ cần 1 lần thu mồi trước khi có giá trị hợp lệ.
                _gpuAvailable = PdhCollectQueryData(_pdhQuery) == 0;
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException)
        {
            _gpuAvailable = false;
        }

        if (!_gpuAvailable && _pdhQuery != IntPtr.Zero)
        {
            PdhCloseQuery(_pdhQuery);
            _pdhQuery = IntPtr.Zero;
        }

        SampleCpu();
    }

    /// <summary>
    /// Lấy mẫu định kỳ trên luồng nền và gọi <paramref name="onSample"/> sau mỗi lần đo cho tới khi bị hủy.
    /// Lỗi đọc một bộ đếm chỉ làm giá trị đó thành null, không dừng vòng lặp.
    /// Khi vòng lặp kết thúc (hủy), monitor tự giải phóng bộ đếm PDH.
    /// </summary>
    public Task RunAsync(Action<SystemUsageSnapshot> onSample, TimeSpan interval, CancellationToken cancellationToken)
    {
        return Task.Run(async () =>
        {
            using var timer = new PeriodicTimer(interval);
            try
            {
                while (await timer.WaitForNextTickAsync(cancellationToken).ConfigureAwait(false))
                {
                    var snapshot = Sample();
                    if (cancellationToken.IsCancellationRequested)
                    {
                        break;
                    }

                    onSample(snapshot);
                }
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
            }
            finally
            {
                Dispose();
            }
        }, CancellationToken.None);
    }

    public SystemUsageSnapshot Sample()
    {
        lock (_sync)
        {
            if (_disposed)
            {
                return new SystemUsageSnapshot(null, null, 0, 0, null);
            }

            var cpu = SampleCpu();
            var (ramPercent, usedGb, totalGb) = SampleRam();
            var gpu = SampleGpu();
            return new SystemUsageSnapshot(cpu, ramPercent, usedGb, totalGb, gpu);
        }
    }

    private double? SampleCpu()
    {
        if (!GetSystemTimes(out var idleFt, out var kernelFt, out var userFt))
        {
            return null;
        }

        var idle = ToUInt64(idleFt);
        var kernel = ToUInt64(kernelFt);
        var user = ToUInt64(userFt);

        double? result = null;
        if (_hasPrevCpu)
        {
            var idleDelta = idle - _prevIdle;
            // Thời gian kernel đã bao gồm thời gian idle.
            var totalDelta = (kernel - _prevKernel) + (user - _prevUser);
            if (totalDelta > 0)
            {
                result = Math.Clamp(100.0 * (1.0 - (double)idleDelta / totalDelta), 0.0, 100.0);
            }
        }

        _prevIdle = idle;
        _prevKernel = kernel;
        _prevUser = user;
        _hasPrevCpu = true;
        return result;
    }

    private static (double? Percent, double UsedGb, double TotalGb) SampleRam()
    {
        var status = new MemoryStatusEx { dwLength = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        if (!GlobalMemoryStatusEx(ref status) || status.ullTotalPhys == 0)
        {
            return (null, 0, 0);
        }

        const double gb = 1024.0 * 1024.0 * 1024.0;
        var used = status.ullTotalPhys - status.ullAvailPhys;
        return (100.0 * used / status.ullTotalPhys, used / gb, status.ullTotalPhys / gb);
    }

    private double? SampleGpu()
    {
        if (!_gpuAvailable || _pdhQuery == IntPtr.Zero)
        {
            return null;
        }

        if (PdhCollectQueryData(_pdhQuery) != 0)
        {
            return null;
        }

        uint bufferSize = 0;
        var status = PdhGetFormattedCounterArray(_gpuCounter, PdhFmtDouble, ref bufferSize, out _, IntPtr.Zero);
        if (status != PdhMoreData || bufferSize == 0)
        {
            // Không có engine nào (ví dụ chưa có tiến trình dùng GPU) -> 0%.
            return status == 0 ? 0.0 : null;
        }

        var buffer = Marshal.AllocHGlobal((int)bufferSize);
        try
        {
            status = PdhGetFormattedCounterArray(_gpuCounter, PdhFmtDouble, ref bufferSize, out var itemCount, buffer);
            if (status != 0)
            {
                return null;
            }

            // Cộng % theo (GPU, loại engine), ví dụ "luid_0x..._0x..._phys_0" + "engtype_3D".
            var sums = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
            var itemSize = Marshal.SizeOf<PdhFmtCounterValueItem>();
            for (var i = 0; i < itemCount; i++)
            {
                var item = Marshal.PtrToStructure<PdhFmtCounterValueItem>(buffer + (i * itemSize));
                if (item.Value.CStatus != PdhCstatusValidData && item.Value.CStatus != PdhCstatusNewData)
                {
                    continue;
                }

                var name = Marshal.PtrToStringUni(item.Name) ?? string.Empty;
                var key = BuildEngineGroupKey(name);
                sums[key] = sums.TryGetValue(key, out var acc) ? acc + item.Value.DoubleValue : item.Value.DoubleValue;
            }

            if (sums.Count == 0)
            {
                return 0.0;
            }

            return Math.Clamp(sums.Values.Max(), 0.0, 100.0);
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }
    }

    private static string BuildEngineGroupKey(string instanceName)
    {
        // Dạng: pid_1234_luid_0x00000000_0x0000C9E1_phys_0_eng_0_engtype_3D
        var luidIndex = instanceName.IndexOf("luid_", StringComparison.OrdinalIgnoreCase);
        var engIndex = instanceName.IndexOf("_eng_", StringComparison.OrdinalIgnoreCase);
        var typeIndex = instanceName.IndexOf("engtype_", StringComparison.OrdinalIgnoreCase);

        var adapter = luidIndex >= 0 && engIndex > luidIndex
            ? instanceName[luidIndex..engIndex]
            : string.Empty;
        var engineType = typeIndex >= 0 ? instanceName[typeIndex..] : instanceName;
        return adapter + "|" + engineType;
    }

    private static ulong ToUInt64(FileTime ft) => ((ulong)ft.High << 32) | ft.Low;

    public void Dispose()
    {
        lock (_sync)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            if (_pdhQuery != IntPtr.Zero)
            {
                PdhCloseQuery(_pdhQuery);
                _pdhQuery = IntPtr.Zero;
            }
        }
    }

    #region Win32 interop

    [StructLayout(LayoutKind.Sequential)]
    private struct FileTime
    {
        public uint Low;
        public uint High;
    }

    [StructLayout(LayoutKind.Sequential)]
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

    [StructLayout(LayoutKind.Sequential)]
    private struct PdhFmtCounterValueItem
    {
        public IntPtr Name;
        public PdhFmtCounterValue Value;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetSystemTimes(out FileTime idleTime, out FileTime kernelTime, out FileTime userTime);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx buffer);

    [DllImport("pdh.dll", EntryPoint = "PdhOpenQueryW", CharSet = CharSet.Unicode)]
    private static extern uint PdhOpenQuery(string? dataSource, IntPtr userData, out IntPtr query);

    [DllImport("pdh.dll", EntryPoint = "PdhAddEnglishCounterW", CharSet = CharSet.Unicode)]
    private static extern uint PdhAddEnglishCounter(IntPtr query, string counterPath, IntPtr userData, out IntPtr counter);

    [DllImport("pdh.dll")]
    private static extern uint PdhCollectQueryData(IntPtr query);

    [DllImport("pdh.dll", EntryPoint = "PdhGetFormattedCounterArrayW", CharSet = CharSet.Unicode)]
    private static extern uint PdhGetFormattedCounterArray(
        IntPtr counter,
        uint format,
        ref uint bufferSize,
        out uint itemCount,
        IntPtr itemBuffer);

    [DllImport("pdh.dll")]
    private static extern uint PdhCloseQuery(IntPtr query);

    #endregion
}
