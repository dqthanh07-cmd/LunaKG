"""
Bộ tự nhận diện phần cứng & phân hạng 5 cấp máy (Tier 0 -> Tier 4) cho LunaMedia Watermark Remover:
- 100% cục bộ, không gọi mạng, chạy nhanh (< 200ms khi đã cache thăm dò codec theo phiên).
- Đo tài nguyên thực tế (CPU threads/vendor, RAM tổng & trống qua GlobalMemoryStatusEx,
  GPU CUDA / VRAM tổng & trống / kiến trúc SM, DirectML, OpenVINO, FFmpeg hardware codec).
- Phân hạng 5 cấp (Tier 0..4) theo tài nguyên trống thực tế (Runtime Safety Governor) và hỗ trợ
  3 mức phân tải: auto (Tự động), eco (Êm máy), max (Tối đa tốc độ).
- Quy tắc an toàn bắt buộc:
  * GTX 10-series (SM <= 6.1): tự giữ FP32 (use_fp16=False) để tránh NaN/chậm.
  * SM 7.x (RTX 20 / GTX 16): bật FP16, tắt TF32.
  * SM >= 8.0 (RTX 30/40/50): bật FP16 + TF32.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import gc
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_GIB = 1024 * 1024 * 1024
_MIB = 1024 * 1024

_VALID_PERF_PROFILES = ("auto", "eco", "max")

# Cache thăm dò codec theo phiên tiến trình (chỉ cache khả năng phần cứng tĩnh, KHÔNG cache RAM/VRAM trống)
_CODEC_PROBE_CACHE: dict[str, dict[str, bool]] = {}
_DISK_CACHE_TTL_SECONDS = 6 * 3600
_DISK_CACHE_PATH = Path(tempfile.gettempdir()) / "lunamedia_hw_codec_cache_v1.json"


@dataclass
class HardwareProfile:
    tier: int
    tier_label: str
    perf_profile: str
    summary_text: str
    cpu_threads: int
    cpu_vendor: str
    cpu_workers: int
    total_ram_gb: float
    avail_ram_gb: float
    use_cuda: bool
    gpu_name: str
    total_vram_gb: float
    free_vram_gb: float
    sm_major: int
    sm_minor: int
    use_fp16: bool
    use_tf32: bool
    use_pinned_memory: bool
    cuda_streams: int
    vram_pixel_budget: int
    enc_dec_batch_pixels: int
    default_chunk_size: int
    ram_ring_budget_bytes: int
    chunk_queue_depth: int
    writer_queue_depth: int
    prefetch_frames: int
    preferred_encoder: str
    encoder_label: str
    x264_preset: str
    preferred_decoder: str
    balanced_backend: str
    hybrid_cpu_gpu_enabled: bool
    recommended_mode: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_perf_profile(perf_profile: str | None) -> str:
    val = (perf_profile or "auto").strip().lower()
    return val if val in _VALID_PERF_PROFILES else "auto"


def get_memory_info_gb() -> tuple[float, float]:
    """Đọc (total_ram_gb, avail_ram_gb) cục bộ qua GlobalMemoryStatusEx trên Windows."""
    if os.name == "nt":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total_gb = float(status.ullTotalPhys) / float(_GIB)
                avail_gb = float(status.ullAvailPhys) / float(_GIB)
                return round(total_gb, 2), round(avail_gb, 2)
        except (AttributeError, OSError):
            pass

    # Fallback POSIX /proc/meminfo
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            total_kb = 0.0
            avail_kb = 0.0
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = float(line.split()[1])
            if total_kb > 0:
                total_gb = total_kb / (1024.0 * 1024.0)
                avail_gb = (avail_kb if avail_kb > 0 else total_kb * 0.5) / (1024.0 * 1024.0)
                return round(total_gb, 2), round(avail_gb, 2)
        except OSError:
            pass

    return 8.0, 4.0


def detect_cpu_vendor() -> str:
    """Nhận diện nhanh hãng CPU ('intel' | 'amd' | 'generic') không gọi tiến trình ngoài."""
    candidates = [
        os.environ.get("PROCESSOR_IDENTIFIER", ""),
        platform.processor(),
    ]
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                for val_name in ("VendorIdentifier", "ProcessorNameString"):
                    try:
                        val, _ = winreg.QueryValueEx(key, val_name)
                        if isinstance(val, str):
                            candidates.append(val)
                    except OSError:
                        pass
        except Exception:
            pass

    joined = " ".join(candidates).lower()
    if "intel" in joined or "genuineintel" in joined:
        return "intel"
    if "amd" in joined or "authenticamd" in joined or "ryzen" in joined:
        return "amd"
    return "generic"


def _probe_cuda_gpu() -> dict[str, Any]:
    """Đọc an toàn GPU NVIDIA CUDA, VRAM tổng/trống và kiến trúc SM (không crash nếu thiếu torch)."""
    info = {
        "use_cuda": False,
        "gpu_name": "",
        "total_vram_gb": 0.0,
        "free_vram_gb": 0.0,
        "sm_major": 0,
        "sm_minor": 0,
    }
    if importlib.util.find_spec("torch") is None:
        return info

    try:
        import torch

        if not torch.cuda.is_available():
            return info

        props = torch.cuda.get_device_properties(0)
        total_vram_gb = float(props.total_memory) / float(_GIB)
        free_vram_gb = total_vram_gb * 0.85
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            if total_bytes > 0:
                total_vram_gb = float(total_bytes) / float(_GIB)
                free_vram_gb = float(free_bytes) / float(_GIB)
        except Exception:
            pass

        info.update(
            {
                "use_cuda": True,
                "gpu_name": str(props.name).strip(),
                "total_vram_gb": round(total_vram_gb, 2),
                "free_vram_gb": round(free_vram_gb, 2),
                "sm_major": int(props.major),
                "sm_minor": int(props.minor),
            }
        )
    except Exception:
        pass
    return info


def _probe_onnx_accelerators() -> tuple[bool, bool]:
    """Kiểm tra nhanh DirectML và OpenVINO qua onnxruntime/openvino (không crash)."""
    has_dml = False
    has_openvino = False
    if importlib.util.find_spec("onnxruntime") is not None:
        try:
            import onnxruntime as ort

            providers = set(ort.get_available_providers() or [])
            has_dml = "DmlExecutionProvider" in providers
            has_openvino = "OpenVINOExecutionProvider" in providers
        except Exception:
            pass
    if not has_openvino and importlib.util.find_spec("openvino") is not None:
        has_openvino = True
    return has_dml, has_openvino


def _test_ffmpeg_encoder_1frame(encoder_name: str, extra_args: list[str], ffmpeg_bin: str) -> bool:
    """Kiểm thử nhanh 1-frame FFmpeg encoder (timeout ngắn, không tạo file trên đĩa)."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.04",
        "-frames:v",
        "1",
        "-c:v",
        encoder_name,
        *extra_args,
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=4)
        return res.returncode == 0
    except Exception:
        return False


def _test_cuvid_decoder(ffmpeg_bin: str, use_cuda: bool) -> bool:
    """Kiểm tra nhanh khả năng giải mã phần cứng h264_cuvid (NVDEC)."""
    if not use_cuda:
        return False

    # Kiểm tra trực tiếp bằng PyAV nếu sẵn có (rất nhanh ~1-5ms)
    if importlib.util.find_spec("av") is not None:
        try:
            import av

            codec = av.codec.Codec("h264_cuvid", "r")
            if codec is not None:
                return True
        except Exception:
            pass

    # Fallback kiểm tra danh sách decoder của FFmpeg
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-decoders"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return res.returncode == 0 and "h264_cuvid" in (res.stdout or "")
    except Exception:
        return False


def _load_disk_codec_cache(cache_key: str) -> dict[str, bool] | None:
    try:
        if not _DISK_CACHE_PATH.is_file():
            return None
        data = json.loads(_DISK_CACHE_PATH.read_text(encoding="utf-8"))
        entry = data.get(cache_key)
        if not isinstance(entry, dict):
            return None
        ts = float(entry.get("ts", 0.0))
        if (time.time() - ts) > _DISK_CACHE_TTL_SECONDS:
            return None
        codecs = entry.get("codecs")
        if isinstance(codecs, dict):
            return {str(k): bool(v) for k, v in codecs.items()}
    except Exception:
        pass
    return None


def _save_disk_codec_cache(cache_key: str, codecs: dict[str, bool]) -> None:
    try:
        data: dict[str, Any] = {}
        if _DISK_CACHE_PATH.is_file():
            try:
                loaded = json.loads(_DISK_CACHE_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        data[cache_key] = {"ts": time.time(), "codecs": codecs}
        tmp_path = _DISK_CACHE_PATH.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(_DISK_CACHE_PATH)
    except Exception:
        pass


def _probe_ffmpeg_codecs_cached(use_cuda: bool, gpu_name: str, cpu_vendor: str) -> dict[str, bool]:
    """Thăm dò nhanh 1-frame h264_nvenc/h264_qsv/h264_amf/h264_cuvid có cache phiên & đĩa."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return {
            "h264_nvenc": False,
            "h264_qsv": False,
            "h264_amf": False,
            "h264_cuvid": False,
        }

    try:
        mtime = int(Path(ffmpeg_bin).stat().st_mtime)
    except OSError:
        mtime = 0
    cache_key = f"{ffmpeg_bin}|{mtime}|{int(use_cuda)}|{gpu_name}|{cpu_vendor}"

    if cache_key in _CODEC_PROBE_CACHE:
        return dict(_CODEC_PROBE_CACHE[cache_key])

    disk_hit = _load_disk_codec_cache(cache_key)
    if disk_hit is not None:
        _CODEC_PROBE_CACHE[cache_key] = dict(disk_hit)
        return dict(disk_hit)

    result = {
        "h264_nvenc": False,
        "h264_qsv": False,
        "h264_amf": False,
        "h264_cuvid": False,
    }

    # Chạy song song các phép kiểm thử codec phù hợp để giữ độ trễ cực thấp
    tasks: dict[str, tuple[Any, ...]] = {}
    if use_cuda:
        tasks["h264_nvenc"] = (_test_ffmpeg_encoder_1frame, "h264_nvenc", ["-preset", "p4"], ffmpeg_bin)
        tasks["h264_cuvid"] = (_test_cuvid_decoder, ffmpeg_bin, True)
    if not use_cuda or cpu_vendor == "intel":
        tasks["h264_qsv"] = (_test_ffmpeg_encoder_1frame, "h264_qsv", ["-preset", "veryfast"], ffmpeg_bin)
    if not use_cuda or cpu_vendor == "amd":
        tasks["h264_amf"] = (_test_ffmpeg_encoder_1frame, "h264_amf", ["-quality", "speed"], ffmpeg_bin)

    with ThreadPoolExecutor(max_workers=max(1, len(tasks)), thread_name_prefix="hw-codec") as pool:
        futures = {name: pool.submit(spec[0], *spec[1:]) for name, spec in tasks.items()}
        for name, fut in futures.items():
            try:
                result[name] = bool(fut.result(timeout=5))
            except Exception:
                result[name] = False

    _CODEC_PROBE_CACHE[cache_key] = dict(result)
    _save_disk_codec_cache(cache_key, result)
    return result


def _raw_tier_from_resources(
    cpu_threads: int,
    total_ram_gb: float,
    avail_ram_gb: float,
    use_cuda: bool,
    eff_vram_gb: float,
) -> int:
    """Tính hạng máy gốc (0..4) theo bảng mục 5.2 từ tài nguyên khả dụng."""
    if use_cuda and eff_vram_gb >= 3.0 and avail_ram_gb >= 2.5:
        if (
            eff_vram_gb >= 14.5
            and cpu_threads >= 16
            and total_ram_gb >= 30.0
            and avail_ram_gb >= 10.0
        ):
            return 4
        if (
            eff_vram_gb >= 7.0
            and cpu_threads >= 8
            and total_ram_gb >= 15.0
            and avail_ram_gb >= 5.0
        ):
            return 3
        return 2

    # Không có CUDA hoặc VRAM trống quá thấp (< 3.0 GB)
    if cpu_threads <= 4 or total_ram_gb <= 8.5 or avail_ram_gb < 2.5:
        return 0
    if cpu_threads >= 6 and total_ram_gb >= 10.0 and avail_ram_gb >= 2.5:
        return 1
    return 0


def classify_hardware_tier(
    cpu_threads: int,
    total_ram_gb: float,
    avail_ram_gb: float,
    use_cuda: bool,
    total_vram_gb: float,
    free_vram_gb: float,
    sm_major: int,
    sm_minor: int,
    has_dml: bool = False,
    has_openvino: bool = False,
    perf_profile: str = "auto",
) -> dict[str, Any]:
    """
    Hàm thuần phân hạng phần cứng Tier 0 -> Tier 4 theo bảng mục 5.2, có tính tài nguyên trống
    thực tế (min(total_vram_gb, free_vram_gb + 0.5) và avail_ram_gb) và mức phân tải (auto|eco|max).
    """
    cpu_threads = max(1, int(cpu_threads or 1))
    total_ram_gb = max(0.5, float(total_ram_gb or 0.5))
    avail_ram_gb = max(0.1, min(total_ram_gb, float(avail_ram_gb or 0.1)))
    use_cuda = bool(use_cuda)
    total_vram_gb = max(0.0, float(total_vram_gb or 0.0)) if use_cuda else 0.0
    free_vram_gb = max(0.0, min(total_vram_gb, float(free_vram_gb or 0.0))) if use_cuda else 0.0
    sm_major = max(0, int(sm_major or 0)) if use_cuda else 0
    sm_minor = max(0, int(sm_minor or 0)) if use_cuda else 0
    perf_profile = _normalize_perf_profile(perf_profile)

    warnings_list: list[str] = []

    # Tài nguyên trống thực tế (Runtime Safety Governor)
    eff_vram_gb = min(total_vram_gb, free_vram_gb + 0.5) if use_cuda and total_vram_gb > 0.0 else 0.0

    # Hạng tiềm năng (khi máy rảnh) so với hạng thực tế hiện tại
    potential_tier = _raw_tier_from_resources(
        cpu_threads=cpu_threads,
        total_ram_gb=total_ram_gb,
        avail_ram_gb=total_ram_gb * 0.85,
        use_cuda=use_cuda,
        eff_vram_gb=total_vram_gb,
    )
    base_tier = _raw_tier_from_resources(
        cpu_threads=cpu_threads,
        total_ram_gb=total_ram_gb,
        avail_ram_gb=avail_ram_gb,
        use_cuda=use_cuda,
        eff_vram_gb=eff_vram_gb,
    )

    if base_tier < potential_tier:
        if use_cuda:
            warnings_list.append(
                f"Tài nguyên đang bận (trống {avail_ram_gb:.1f}GB RAM, {free_vram_gb:.1f}GB VRAM): "
                f"tự hạ từ Hạng {potential_tier} xuống Hạng {base_tier} để tránh đứng máy."
            )
        else:
            warnings_list.append(
                f"RAM trống thấp ({avail_ram_gb:.1f}GB): tự hạ từ Hạng {potential_tier} "
                f"xuống Hạng {base_tier} để đảm bảo ổn định."
            )

    if use_cuda and eff_vram_gb < 3.0:
        warnings_list.append(
            f"VRAM khả dụng rất thấp ({free_vram_gb:.1f}GB/{total_vram_gb:.1f}GB): "
            "giới hạn kích thước chunk an toàn."
        )

    # Quy tắc bắt buộc theo kiến trúc SM
    use_fp16 = bool(use_cuda and (sm_major >= 7))
    use_tf32 = bool(use_cuda and (sm_major >= 8))
    if use_cuda and sm_major <= 6:
        warnings_list.append(
            f"GPU kiến trúc SM {sm_major}.{sm_minor} (<= 6.1): tự động giữ FP32 để tránh lỗi NaN/chậm."
        )

    # Áp dụng perf_profile == "eco" (hạ 1 tier, tối thiểu 0)
    tier = max(0, base_tier - 1) if perf_profile == "eco" else base_tier

    # Cấu hình chuẩn theo từng Tier (0..4)
    if tier == 0:
        tier_label = "Hạng 0 · Cơ bản (Máy yếu)"
        cpu_workers = max(1, min(2, cpu_threads - 1))
        use_pinned_memory = False
        cuda_streams = 1 if use_cuda else 0
        vram_pixel_budget = 3_500_000 if use_cuda else 2_500_000
        enc_dec_batch_pixels = 800_000
        default_chunk_size = 16
        ram_ring_budget_bytes = min(512 * _MIB, int(max(0.25, avail_ram_gb) * 0.25 * _GIB))
        chunk_queue_depth = 1
        writer_queue_depth = 8
        prefetch_frames = 16
        x264_preset = "ultrafast" if cpu_threads <= 4 else "veryfast"
        hybrid_cpu_gpu_enabled = False
        recommended_mode = "fast"
    elif tier == 1:
        tier_label = "Hạng 1 · CPU Đa nhân / GPU Tích hợp"
        cpu_workers = max(2, min(8, cpu_threads - 2)) if cpu_threads >= 4 else max(1, cpu_threads - 1)
        use_pinned_memory = False
        cuda_streams = 1 if use_cuda else 0
        vram_pixel_budget = 4_500_000
        enc_dec_batch_pixels = 1_000_000
        default_chunk_size = 32
        ram_ring_budget_bytes = min(2 * _GIB, int(max(0.5, avail_ram_gb) * 0.25 * _GIB))
        chunk_queue_depth = 2
        writer_queue_depth = 16
        prefetch_frames = 32
        x264_preset = "veryfast"
        hybrid_cpu_gpu_enabled = False
        recommended_mode = "balanced"
    elif tier == 2:
        tier_label = "Hạng 2 · NVIDIA Phổ thông (4–6GB VRAM)"
        cpu_workers = max(2, min(4, cpu_threads - 2)) if cpu_threads >= 4 else max(1, cpu_threads - 1)
        use_pinned_memory = bool(use_cuda and avail_ram_gb >= 3.0)
        cuda_streams = 1 if use_cuda else 0
        vram_pixel_budget = 5_000_000
        enc_dec_batch_pixels = 1_000_000
        default_chunk_size = 45
        ram_ring_budget_bytes = min(3 * _GIB, int(max(1.0, avail_ram_gb) * 0.25 * _GIB))
        chunk_queue_depth = 3
        writer_queue_depth = 24
        prefetch_frames = 48
        x264_preset = "veryfast"
        hybrid_cpu_gpu_enabled = False
        recommended_mode = "ai"
    elif tier == 3:
        tier_label = "Hạng 3 · NVIDIA Tầm trung (8–12GB VRAM)"
        cpu_workers = max(4, min(6, cpu_threads - 2))
        use_pinned_memory = bool(use_cuda and avail_ram_gb >= 4.0)
        cuda_streams = 2 if use_cuda else 0
        vram_pixel_budget = 12_000_000
        enc_dec_batch_pixels = 2_000_000
        default_chunk_size = 70
        ram_ring_budget_bytes = min(8 * _GIB, int(max(2.0, avail_ram_gb) * 0.30 * _GIB))
        chunk_queue_depth = 5
        writer_queue_depth = 48
        prefetch_frames = 96
        x264_preset = "veryfast"
        hybrid_cpu_gpu_enabled = bool(use_cuda and cpu_threads >= 6)
        recommended_mode = "ai"
    else:
        tier = 4
        tier_label = "Hạng 4 · Máy trạm Cao cấp (≥16GB VRAM)"
        cpu_workers = max(6, min(8, cpu_threads - 2))
        use_pinned_memory = bool(use_cuda and avail_ram_gb >= 6.0)
        cuda_streams = 3 if use_cuda else 0
        vram_pixel_budget = 28_000_000
        enc_dec_batch_pixels = 4_000_000
        default_chunk_size = 100
        ram_ring_budget_bytes = min(16 * _GIB, int(max(4.0, avail_ram_gb) * 0.35 * _GIB))
        chunk_queue_depth = 8
        writer_queue_depth = 64
        prefetch_frames = 144
        x264_preset = "faster"
        hybrid_cpu_gpu_enabled = bool(use_cuda and cpu_threads >= 8)
        recommended_mode = "ai"

    # Áp dụng giới hạn theo perf_profile
    safe_cpu_cap = max(1, cpu_threads - 2) if cpu_threads >= 6 else max(1, cpu_threads - 1)
    if perf_profile == "eco":
        cpu_workers = min(cpu_workers, max(1, cpu_threads // 2))
        ram_ring_budget_bytes = min(ram_ring_budget_bytes, 2 * _GIB)
        cuda_streams = min(cuda_streams, 1)
        chunk_queue_depth = min(chunk_queue_depth, 2)
        writer_queue_depth = min(writer_queue_depth, 16)
        prefetch_frames = min(prefetch_frames, 32)
        hybrid_cpu_gpu_enabled = False
    elif perf_profile == "max":
        cpu_workers = min(safe_cpu_cap, cpu_workers + 2)
        chunk_queue_depth = min(10, chunk_queue_depth + 2)
        writer_queue_depth = min(96, writer_queue_depth + 16)
        prefetch_frames = min(224, int(round(prefetch_frames * 1.35)))
        if use_cuda and tier >= 2:
            vram_pixel_budget = int(vram_pixel_budget * 1.15)
            hybrid_cpu_gpu_enabled = bool(cpu_threads >= 6 and avail_ram_gb >= 4.0)

    # Đảm bảo không bao giờ chiếm hết luồng Windows và RAM tối thiểu hợp lệ
    cpu_workers = max(1, min(safe_cpu_cap, cpu_workers))
    ram_ring_budget_bytes = max(128 * _MIB, int(ram_ring_budget_bytes))

    # Chọn backend cho chế độ Cân Bằng 3.5
    if use_cuda and hybrid_cpu_gpu_enabled:
        balanced_backend = "cuda_hybrid"
    elif use_cuda:
        balanced_backend = "cuda"
    elif has_dml:
        balanced_backend = "dml"
    elif has_openvino:
        balanced_backend = "openvino"
    else:
        balanced_backend = "cpu_temporal"

    if not use_cuda and tier == 0:
        warnings_list.append(
            "Máy không có GPU NVIDIA CUDA và cấu hình thấp: ưu tiên Chế độ Siêu Tốc 2.0 để chạy mượt."
        )

    return {
        "tier": tier,
        "tier_label": tier_label,
        "perf_profile": perf_profile,
        "cpu_workers": cpu_workers,
        "use_fp16": use_fp16,
        "use_tf32": use_tf32,
        "use_pinned_memory": use_pinned_memory,
        "cuda_streams": cuda_streams,
        "vram_pixel_budget": vram_pixel_budget,
        "enc_dec_batch_pixels": enc_dec_batch_pixels,
        "default_chunk_size": default_chunk_size,
        "ram_ring_budget_bytes": ram_ring_budget_bytes,
        "chunk_queue_depth": chunk_queue_depth,
        "writer_queue_depth": writer_queue_depth,
        "prefetch_frames": prefetch_frames,
        "x264_preset": x264_preset,
        "balanced_backend": balanced_backend,
        "hybrid_cpu_gpu_enabled": hybrid_cpu_gpu_enabled,
        "recommended_mode": recommended_mode,
        "warnings": warnings_list,
    }


def _short_gpu_label(gpu_name: str, total_vram_gb: float, cpu_vendor: str) -> str:
    if gpu_name:
        clean = gpu_name.strip()
        for prefix in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "Intel(R) "):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :].strip()
                break
        if total_vram_gb >= 1.0:
            vram_txt = f"{int(round(total_vram_gb))}GB"
            if vram_txt.lower() not in clean.lower():
                return f"{clean} {vram_txt}"
        return clean
    if cpu_vendor == "intel":
        return "CPU Intel"
    if cpu_vendor == "amd":
        return "CPU AMD"
    return "CPU"


def _choose_encoder_and_decoder(
    use_cuda: bool,
    codec_caps: dict[str, bool],
) -> tuple[str, str, str]:
    """Ưu tiên NVENC -> QSV -> AMF -> libx264; giải mã CUVID -> PyAV AUTO."""
    if use_cuda and codec_caps.get("h264_nvenc"):
        preferred_encoder, encoder_label = "h264_nvenc", "NVENC"
    elif codec_caps.get("h264_qsv"):
        preferred_encoder, encoder_label = "h264_qsv", "QSV"
    elif codec_caps.get("h264_amf"):
        preferred_encoder, encoder_label = "h264_amf", "AMF"
    else:
        preferred_encoder, encoder_label = "libx264", "x264"

    preferred_decoder = "cuvid" if (use_cuda and codec_caps.get("h264_cuvid")) else "pyav_auto"
    return preferred_encoder, encoder_label, preferred_decoder


def probe_hardware_profile(
    perf_profile: str = "auto",
    probe_ffmpeg_codecs: bool = True,
) -> HardwareProfile:
    """
    Thăm dò đầy đủ phần cứng cục bộ + tài nguyên trống hiện tại và trả về HardwareProfile.
    An toàn không crash trên mọi máy Windows (thiếu torch/CUDA/FFmpeg đều có fallback sạch).
    """
    perf_profile = _normalize_perf_profile(perf_profile)
    cpu_threads = max(1, int(os.cpu_count() or 1))
    cpu_vendor = detect_cpu_vendor()
    total_ram_gb, avail_ram_gb = get_memory_info_gb()
    gpu_info = _probe_cuda_gpu()
    has_dml, has_openvino = _probe_onnx_accelerators()

    classified = classify_hardware_tier(
        cpu_threads=cpu_threads,
        total_ram_gb=total_ram_gb,
        avail_ram_gb=avail_ram_gb,
        use_cuda=gpu_info["use_cuda"],
        total_vram_gb=gpu_info["total_vram_gb"],
        free_vram_gb=gpu_info["free_vram_gb"],
        sm_major=gpu_info["sm_major"],
        sm_minor=gpu_info["sm_minor"],
        has_dml=has_dml,
        has_openvino=has_openvino,
        perf_profile=perf_profile,
    )

    if probe_ffmpeg_codecs:
        codec_caps = _probe_ffmpeg_codecs_cached(
            use_cuda=gpu_info["use_cuda"],
            gpu_name=gpu_info["gpu_name"],
            cpu_vendor=cpu_vendor,
        )
    else:
        codec_caps = {
            "h264_nvenc": bool(gpu_info["use_cuda"]),
            "h264_qsv": False,
            "h264_amf": False,
            "h264_cuvid": bool(gpu_info["use_cuda"]),
        }

    preferred_encoder, encoder_label, preferred_decoder = _choose_encoder_and_decoder(
        use_cuda=gpu_info["use_cuda"],
        codec_caps=codec_caps,
    )

    ram_round_gb = max(1, int(round(total_ram_gb)))
    gpu_short = _short_gpu_label(gpu_info["gpu_name"], gpu_info["total_vram_gb"], cpu_vendor)
    summary_text = (
        f"Hạng {classified['tier']} · {gpu_short} · {cpu_threads}T CPU · {ram_round_gb}GB RAM"
    )

    return HardwareProfile(
        tier=classified["tier"],
        tier_label=classified["tier_label"],
        perf_profile=classified["perf_profile"],
        summary_text=summary_text,
        cpu_threads=cpu_threads,
        cpu_vendor=cpu_vendor,
        cpu_workers=classified["cpu_workers"],
        total_ram_gb=total_ram_gb,
        avail_ram_gb=avail_ram_gb,
        use_cuda=gpu_info["use_cuda"],
        gpu_name=gpu_info["gpu_name"] or "Không có GPU CUDA",
        total_vram_gb=gpu_info["total_vram_gb"],
        free_vram_gb=gpu_info["free_vram_gb"],
        sm_major=gpu_info["sm_major"],
        sm_minor=gpu_info["sm_minor"],
        use_fp16=classified["use_fp16"],
        use_tf32=classified["use_tf32"],
        use_pinned_memory=classified["use_pinned_memory"],
        cuda_streams=classified["cuda_streams"],
        vram_pixel_budget=classified["vram_pixel_budget"],
        enc_dec_batch_pixels=classified["enc_dec_batch_pixels"],
        default_chunk_size=classified["default_chunk_size"],
        ram_ring_budget_bytes=classified["ram_ring_budget_bytes"],
        chunk_queue_depth=classified["chunk_queue_depth"],
        writer_queue_depth=classified["writer_queue_depth"],
        prefetch_frames=classified["prefetch_frames"],
        preferred_encoder=preferred_encoder,
        encoder_label=encoder_label,
        x264_preset=classified["x264_preset"],
        preferred_decoder=preferred_decoder,
        balanced_backend=classified["balanced_backend"],
        hybrid_cpu_gpu_enabled=classified["hybrid_cpu_gpu_enabled"],
        recommended_mode=classified["recommended_mode"],
        warnings=classified["warnings"],
    )


def runtime_check_memory_pressure(
    profile: HardwareProfile | None,
    cur_chunk_size: int,
) -> tuple[int, bool]:
    """
    Kiểm tra áp lực RAM/VRAM trực tiếp trong lúc chạy:
    - Nếu RAM trống < 2.0 GB hoặc VRAM trống < 1.5 GB: giải phóng cache + giảm đôi chunk_size (min 8).
    - Nếu RAM trống < 3.0 GB hoặc VRAM trống < 2.2 GB: co nhẹ 25% chunk_size (min 12).
    Trả về (new_chunk_size, under_pressure).
    """
    cur_chunk_size = max(1, int(cur_chunk_size or 16))
    _, avail_ram_gb = get_memory_info_gb()

    free_vram_gb: float | None = None
    use_cuda = bool(profile.use_cuda) if profile is not None else False
    if use_cuda and importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info(0)
                free_vram_gb = float(free_bytes) / float(_GIB)
        except Exception:
            free_vram_gb = None

    severe_ram = avail_ram_gb < 2.0
    severe_vram = free_vram_gb is not None and free_vram_gb < 1.5
    if severe_ram or severe_vram:
        gc.collect()
        if severe_vram:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return max(8, cur_chunk_size // 2), True

    moderate_ram = avail_ram_gb < 3.0
    moderate_vram = free_vram_gb is not None and free_vram_gb < 2.2
    if moderate_ram or moderate_vram:
        return max(12, int(cur_chunk_size * 0.75)), True

    return cur_chunk_size, False


def select_ffmpeg_encoder(profile: HardwareProfile | None) -> tuple[str, list[str], str]:
    """
    Trả về (codec_name, ffmpeg_video_args, encoder_label) theo hồ sơ phần cứng.
    Hỗ trợ h264_nvenc -> h264_qsv -> h264_amf -> libx264 (preset theo hạng máy).
    """
    enc = profile.preferred_encoder if profile is not None else "libx264"
    preset = (profile.x264_preset if profile is not None else "veryfast") or "veryfast"

    if enc == "h264_nvenc":
        return (
            "h264_nvenc",
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                "19",
                "-pix_fmt",
                "yuv420p",
            ],
            "NVENC",
        )
    if enc == "h264_qsv":
        return (
            "h264_qsv",
            [
                "-c:v",
                "h264_qsv",
                "-preset",
                "veryfast",
                "-global_quality",
                "20",
                "-pix_fmt",
                "yuv420p",
            ],
            "QSV",
        )
    if enc == "h264_amf":
        return (
            "h264_amf",
            [
                "-c:v",
                "h264_amf",
                "-quality",
                "speed",
                "-rc",
                "cqp",
                "-qp_i",
                "20",
                "-qp_p",
                "20",
                "-pix_fmt",
                "yuv420p",
            ],
            "AMF",
        )
    return (
        "libx264",
        [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ],
        "x264",
    )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Thăm dò phần cứng cục bộ & phân hạng máy (Tier 0-4) cho LunaMedia."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Xuất đúng 1 dòng JSON UTF-8 hợp lệ ra stdout.",
    )
    parser.add_argument(
        "--perf_profile",
        choices=["auto", "eco", "max"],
        default="auto",
        help="Mức phân tải: auto (Tự động), eco (Êm máy), max (Tối đa tốc độ).",
    )
    parser.add_argument(
        "--no_codec_probe",
        action="store_true",
        help="Bỏ qua kiểm thử 1-frame FFmpeg (dùng suy đoán nhanh).",
    )
    args = parser.parse_args(argv)

    profile = probe_hardware_profile(
        perf_profile=args.perf_profile,
        probe_ffmpeg_codecs=not args.no_codec_probe,
    )

    if args.json:
        print(json.dumps(profile.to_dict(), ensure_ascii=False), flush=True)
    else:
        print(
            f"[Hardware] {profile.summary_text} | Mức: {profile.perf_profile} | "
            f"Encode: {profile.encoder_label} | Decode: {profile.preferred_decoder} | "
            f"Streams: {profile.cuda_streams} | Hybrid: {profile.hybrid_cpu_gpu_enabled} | "
            f"Gợi ý: {profile.recommended_mode}",
            flush=True,
        )
        for w in profile.warnings:
            print(f"[Hardware][Cảnh báo] {w}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
