"""
Bộ thực thi xóa Watermark 2.0 Tốc Độ Cao (Alpha-Aware & Contour-Guided ProPainter 2.0) cho LunaMedia:
1. Auto-Silhouette Mask Extraction: Lấy mẫu khung hình dọc video, phân tích độ lệch nền cục bộ
   và tính nhất quán gradient theo thời gian để tách mặt nạ ôm khít hình dáng logo (bảo toàn 60%-85%
   pixel nền gốc bên trong ô chữ nhật người dùng khoanh).
2. Inverse Alpha Pre-Clean: Ước lượng bản đồ độ mờ alpha(u, v) <= 0.78 và màu logo W(u, v),
   khử ngược hòa trộn bán trong suốt I_pre = clip((I_obs - alpha*W) / (1 - alpha), 0, 255).
3. Shot-Aware / Scene-Cut Chunking: Phát hiện điểm chuyển cảnh (scene cut), ngắt chuỗi trước khi chạy
   ProPainter và không hòa trộn gối đầu qua ranh giới cảnh, triệt tiêu bóng ma.
4. 5 Tối ưu Tăng Tốc GPU/CPU (không sửa repo gốc ProPainter):
   - Tắt cudnn.benchmark (tránh treo dò thuật toán khi độ dài shot thay đổi), bật Ampere TF32 & inference_mode().
   - Single-pass Shared RAFT fnet/cnet (1 lượt/frame thay vì 4 lượt) + adaptive raft_iter=6 cho ROI <= 256px.
   - Runtime-patch PyTorch 2.6 Flash/SDPA attention (F.scaled_dot_product_attention) + cache normalizer
     trong FusionFeedForward + cửa sổ trượt tối ưu (neighbor_length=16, stride=14, ref_stride=25).
   - Mã hóa phần cứng GPU NVIDIA h264_nvenc (tự động fallback libx264 veryfast) + pipeline đa luồng
     (background reader thread + async writer thread + ThreadPoolExecutor cho --mode fast).
   - Báo cáo thời gian thực tên bộ mã hóa (NVENC/x264) và tốc độ xử lý (fps) qua LUNAMEDIA_PROGRESS|.
"""

import argparse
import contextlib
import math
import os
import queue
import subprocess
import sys
import threading
import time
import types
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")

import av
import cv2
import numpy as np
import scipy.ndimage
from PIL import Image

from setup_propainter import ensure_propainter_ready, resolve_propainter_dir
from dynamic_tracker import (
    PrefetchFrameReader,
    available_physical_memory,
    compute_prefetch_frames,
    iter_video_frames_rgb24,
    load_track_cache,
    segment_trajectory,
    track_watermarks_across_video,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class LunaMediaResourceError(RuntimeError):
    """Video hoặc cấu hình vượt quá tài nguyên khả dụng."""


_LAST_PROGRESS_LINE = None
_NVENC_AVAILABLE = None
_LOGGED_COARSE_FLOW_SHAPES = set()


def _make_fallback_hardware_profile(perf_profile="auto"):
    """Hồ sơ phần cứng dự phòng an toàn khi chưa có hardware_profiler.py."""
    perf_profile = (perf_profile or "auto").strip().lower()
    if perf_profile not in ("auto", "eco", "max"):
        perf_profile = "auto"

    cpu_threads = max(1, os.cpu_count() or 4)
    free_ram = available_physical_memory() or (8 * 1024**3)
    avail_ram_gb = round(free_ram / (1024**3), 2)
    total_ram_gb = avail_ram_gb

    use_cuda = False
    gpu_name = "CPU"
    total_vram_gb = 0.0
    free_vram_gb = 0.0
    sm_major, sm_minor = 0, 0
    try:
        import torch

        if torch.cuda.is_available():
            use_cuda = True
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            total_vram_gb = round(props.total_memory / (1024**3), 2)
            sm_major, sm_minor = int(props.major), int(props.minor)
            try:
                free_b, _ = torch.cuda.mem_get_info(0)
                free_vram_gb = round(free_b / (1024**3), 2)
            except Exception:
                free_vram_gb = total_vram_gb
    except Exception:
        pass

    eff_vram = min(total_vram_gb, free_vram_gb + 0.5) if use_cuda else 0.0
    if not use_cuda:
        tier = 1 if (cpu_threads >= 6 and avail_ram_gb >= 4.0) else 0
    elif eff_vram >= 15.0:
        tier = 4
    elif eff_vram >= 7.0:
        tier = 3
    else:
        tier = 2

    if perf_profile == "eco":
        tier = max(0, tier - 1)

    tier_labels = {
        0: "Hạng 0 · Cơ bản",
        1: "Hạng 1 · CPU Đa nhân",
        2: "Hạng 2 · GPU Phổ thông",
        3: "Hạng 3 · GPU Tầm trung",
        4: "Hạng 4 · Máy trạm GPU",
    }
    cpu_workers = max(1, min(6, cpu_threads - 2)) if cpu_threads > 2 else 1
    if perf_profile == "eco":
        cpu_workers = max(1, min(cpu_workers, cpu_threads // 2))
    elif perf_profile == "max":
        cpu_workers = max(1, min(8, cpu_threads - 1))

    use_fp16 = bool(use_cuda and sm_major >= 7)
    use_tf32 = bool(use_cuda and sm_major >= 8)
    use_pinned = bool(use_cuda and avail_ram_gb >= 4.0 and tier >= 2)
    cuda_streams = 2 if (use_cuda and tier >= 3 and perf_profile != "eco") else (1 if use_cuda else 0)
    vram_budget = {0: 4_000_000, 1: 5_000_000, 2: 5_500_000, 3: 10_000_000, 4: 24_000_000}[tier]
    enc_dec_px = {0: 1_000_000, 1: 1_500_000, 2: 1_200_000, 3: 2_000_000, 4: 4_000_000}[tier]
    def_chunk = {0: 24, 1: 40, 2: 60, 3: 100, 4: 120}[tier]
    ram_budget = int(min(avail_ram_gb * 0.30, {0: 0.5, 1: 2.0, 2: 3.0, 3: 6.0, 4: 12.0}[tier]) * (1024**3))
    if perf_profile == "eco":
        ram_budget = min(ram_budget, 2 * 1024**3)
    q_depth = {0: 1, 1: 2, 2: 2, 3: 4, 4: 6}[tier]
    w_depth = {0: 12, 1: 20, 2: 24, 3: 36, 4: 48}[tier]
    pref_frames = {0: 16, 1: 32, 2: 48, 3: 96, 4: 160}[tier]
    has_nvenc = is_nvenc_available() if use_cuda else False
    pref_enc = "h264_nvenc" if has_nvenc else "libx264"
    enc_lbl = "NVENC" if has_nvenc else "x264"
    pref_dec = "cuvid" if (use_cuda and tier >= 2) else "pyav_auto"
    short_gpu = gpu_name.replace("NVIDIA GeForce ", "").strip()
    summary = (
        f"Hạng {tier} · {short_gpu} {total_vram_gb:.0f}GB · {cpu_threads}T CPU · {total_ram_gb:.0f}GB RAM"
        if use_cuda
        else f"Hạng {tier} · CPU {cpu_threads}T · {total_ram_gb:.0f}GB RAM"
    )
    return types.SimpleNamespace(
        tier=tier,
        tier_label=tier_labels[tier],
        perf_profile=perf_profile,
        summary_text=summary,
        cpu_threads=cpu_threads,
        cpu_vendor="generic",
        cpu_workers=cpu_workers,
        total_ram_gb=total_ram_gb,
        avail_ram_gb=avail_ram_gb,
        use_cuda=use_cuda,
        gpu_name=gpu_name,
        total_vram_gb=total_vram_gb,
        free_vram_gb=free_vram_gb,
        sm_major=sm_major,
        sm_minor=sm_minor,
        use_fp16=use_fp16,
        use_tf32=use_tf32,
        use_pinned_memory=use_pinned,
        cuda_streams=cuda_streams,
        vram_pixel_budget=vram_budget,
        enc_dec_batch_pixels=enc_dec_px,
        default_chunk_size=def_chunk,
        ram_ring_budget_bytes=ram_budget,
        chunk_queue_depth=q_depth,
        writer_queue_depth=w_depth,
        prefetch_frames=pref_frames,
        preferred_encoder=pref_enc,
        encoder_label=enc_lbl,
        x264_preset="ultrafast" if tier == 0 else "veryfast",
        preferred_decoder=pref_dec,
        balanced_backend="cuda" if use_cuda else "cpu",
        hybrid_cpu_gpu_enabled=bool(use_cuda and tier >= 3 and cpu_threads >= 6),
        recommended_mode="fast" if tier == 0 else ("balanced" if tier == 1 else "ai"),
        warnings=[],
    )


def get_hardware_profile(perf_profile="auto", hw_profile=None, probe_ffmpeg_codecs=True):
    """Lấy HardwareProfile từ hardware_profiler.py (tự fallback an toàn nếu chưa có module)."""
    if hw_profile is not None:
        return hw_profile
    try:
        from hardware_profiler import probe_hardware_profile

        return probe_hardware_profile(
            perf_profile=perf_profile, probe_ffmpeg_codecs=probe_ffmpeg_codecs
        )
    except Exception:
        return _make_fallback_hardware_profile(perf_profile=perf_profile)


def log_hardware_profile(profile):
    """In 1 dòng log chuẩn hóa cấu hình phần cứng tự nhận diện."""
    if profile is None:
        return
    print(
        f"[Hardware] {profile.summary_text} | Mức: {getattr(profile, 'perf_profile', 'auto')} "
        f"| Encode: {getattr(profile, 'encoder_label', 'x264')} "
        f"| Streams: {getattr(profile, 'cuda_streams', 0)}",
        flush=True,
    )
    for w in getattr(profile, "warnings", None) or []:
        report_warning(w)


def _check_mem_pressure_safe(profile, cur_chunk_size):
    """Gọi runtime_check_memory_pressure từ hardware_profiler nếu có; trả về (new_chunk, pressured)."""
    if profile is None:
        return int(cur_chunk_size), False
    try:
        from hardware_profiler import runtime_check_memory_pressure

        return runtime_check_memory_pressure(profile, int(cur_chunk_size))
    except Exception:
        free_ram = available_physical_memory()
        if free_ram and free_ram < 2 * 1024**3:
            return max(16, int(cur_chunk_size) // 2), True
        return int(cur_chunk_size), False


def _select_encoder_safe(profile):
    """Gọi select_ffmpeg_encoder từ hardware_profiler nếu có; trả về (codec, flags, label) hoặc None."""
    if profile is None:
        return None
    try:
        from hardware_profiler import select_ffmpeg_encoder

        return select_ffmpeg_encoder(profile)
    except Exception:
        return None


def report_progress(percent, stage):
    global _LAST_PROGRESS_LINE
    percent = max(0, min(99, int(percent)))
    line = f"LUNAMEDIA_PROGRESS|{percent}|{stage}"
    if line != _LAST_PROGRESS_LINE:
        _LAST_PROGRESS_LINE = line
        print(line, flush=True)


def report_warning(text):
    print(f"LUNAMEDIA_WARNING|{text}", flush=True)


class _StageTimer:
    """
    Cộng dồn thời gian (giây) theo công đoạn cho 1 lần chạy AI để biết GPU có phải chờ CPU không:
    - "gpu": thời gian gọi inpaint_roi_chunk (ProPainter, gồm cả chép dữ liệu lên/xuống GPU).
    - "cpu": dò chuyển cảnh + chuẩn bị ROI trên luồng chính.
    Thời gian chờ đọc/ghi được truyền vào summary() từ reader / StreamingVideoWriter.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.t_start = time.perf_counter()
        self.acc = {}

    def add(self, name, seconds):
        self.acc[name] = self.acc.get(name, 0.0) + float(seconds)

    @contextlib.contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t0)

    def summary(self, read_wait=0.0, write_wait=0.0):
        total = max(1e-6, time.perf_counter() - self.t_start)
        gpu = self.acc.get("gpu", 0.0)
        cpu = self.acc.get("cpu", 0.0)
        read_wait = float(read_wait or 0.0)
        write_wait = float(write_wait or 0.0)
        extras = {k: v for k, v in self.acc.items() if k not in ("gpu", "cpu")}
        other = max(0.0, total - gpu - cpu - read_wait - write_wait - sum(extras.values()))
        extra_txt = "".join(f" | {k} {v:.1f}s" for k, v in extras.items())
        return (
            f"[Perf] tổng {total:.1f}s | ProPainter GPU {gpu:.1f}s ({100.0 * gpu / total:.0f}%) | "
            f"chờ đọc {read_wait:.1f}s | chuẩn bị CPU {cpu:.1f}s | chờ ghi {write_wait:.1f}s"
            f"{extra_txt} | khác {other:.1f}s"
        )


_PERF = _StageTimer()


def _chunk_queue_depth(chunk_size, width, height, min_depth=2, max_depth=4, hw_profile=None):
    """Số chunk giải mã trước theo RAM trống & HardwareProfile."""
    if hw_profile is not None:
        prof_depth = max(1, int(getattr(hw_profile, "chunk_queue_depth", max_depth)))
        max_depth = max(min_depth, prof_depth)
        ram_budget = int(getattr(hw_profile, "ram_ring_budget_bytes", 0) or 0)
        chunk_bytes = max(1, int(chunk_size) * int(width) * int(height) * 3)
        if ram_budget > 0:
            by_budget = max(1, ram_budget // chunk_bytes)
            return max(1, min(prof_depth, by_budget))
    free_ram = available_physical_memory()
    chunk_bytes = max(1, int(chunk_size) * int(width) * int(height) * 3)
    if not free_ram:
        return min_depth
    return max(min_depth, min(max_depth, int(free_ram * 0.30 // chunk_bytes)))


def _prepare_roi_crops(frames, roi_box, alpha_params, max_workers=4):
    """Cắt ROI + khử Alpha cho danh sách khung hình (song song hóa đa luồng CPU khi >= 16 khung hình)."""
    rx, ry, rw, rh = roi_box
    n = len(frames)
    if alpha_params is None:
        return [f[ry : ry + rh, rx : rx + rw] for f in frames]
    workers = max(1, min(4, int(max_workers or 1)))
    if n < 16 or workers <= 1:
        return [apply_inverse_alpha_preclean(f[ry : ry + rh, rx : rx + rw], alpha_params) for f in frames]

    def _crop_clean(f):
        return apply_inverse_alpha_preclean(f[ry : ry + rh, rx : rx + rw], alpha_params)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lunamedia-crop") as pool:
        return list(pool.map(_crop_clean, frames))


def probe_video(filename):
    """Return (frame_count, width, height, fps) from stream metadata without decoding all frames."""
    with av.open(str(filename)) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise ValueError(f"Không tìm thấy luồng hình trong video: {filename}")

        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        fps = float(rate) if rate else 30.0
        if fps <= 0:
            fps = 30.0

        frame_count = int(stream.frames or 0)
        if frame_count <= 0 and fps > 0:
            if stream.duration and stream.time_base:
                frame_count = int(round(float(stream.duration * stream.time_base) * fps))
            elif container.duration:
                frame_count = int(round(container.duration / av.time_base * fps))

        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)
        return frame_count, width, height, fps


def is_nvenc_available():
    """Kiểm tra nhanh FFmpeg h264_nvenc có khởi chạy thành công trên GPU hiện tại không (cache 1 lần)."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE

    try:
        res = subprocess.run(
            [
                "ffmpeg",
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
                "h264_nvenc",
                "-preset",
                "p4",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=6,
        )
        _NVENC_AVAILABLE = res.returncode == 0
    except Exception:
        _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


def compute_roi_box(width, height, bx, by, bw, bh):
    """
    Tính vùng ROI (rx, ry, rw, rh) bao quanh vùng mục tiêu (bx, by, bw, bh):
    - Thêm lề ngữ cảnh pad = max(48, min(96, max(bw, bh) // 2)).
    - Căn kích thước rw, rh chia hết cho 8 (tối thiểu min(W, 128) x min(H, 128))
      để ProPainter không bao giờ phải resize vùng ROI.
    """
    bx = max(0, min(width - 1, int(bx)))
    by = max(0, min(height - 1, int(by)))
    bw = max(1, min(width - bx, int(bw)))
    bh = max(1, min(height - by, int(bh)))

    pad = max(48, min(96, max(bw, bh) // 2))
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(width, bx + bw + pad)
    y1 = min(height, by + bh + pad)

    max_rw = max(8, width - (width % 8))
    max_rh = max(8, height - (height % 8))
    min_rw = min(max_rw, 128)
    min_rh = min(max_rh, 128)

    rw = min(max_rw, max(min_rw, ((x1 - x0 + 7) // 8) * 8))
    rh = min(max_rh, max(min_rh, ((y1 - y0 + 7) // 8) * 8))

    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    rx = max(0, min(width - rw, cx - rw // 2))
    ry = max(0, min(height - rh, cy - rh // 2))

    if bx < rx:
        rx = max(0, bx)
    elif bx + bw > rx + rw:
        rx = max(0, min(width - rw, bx + bw - rw))

    if by < ry:
        ry = max(0, by)
    elif by + bh > ry + rh:
        ry = max(0, min(height - rh, by + bh - rh))

    return rx, ry, rw, rh


def sample_roi_frames_fast(video_path, crop_box, num_samples=44, start_sec=None, end_sec=None):
    """
    Lấy mẫu nhanh ~32-44 khung hình phân bố đều dọc video (hoặc bên trong khoảng [start_sec, end_sec])
    trong vùng crop_box (x0, y0, x1, y1) bằng PyAV seek/decode. Trả về mảng float32 (N, H, W, 3).
    """
    x0, y0, x1, y1 = crop_box
    samples = []
    seen_pts = set()

    has_start = start_sec is not None and float(start_sec) >= 0.0
    has_end = end_sec is not None and float(end_sec) >= 0.0
    has_time_limit = has_start or has_end

    with av.open(str(video_path)) as container:
        vs = next((s for s in container.streams if s.type == "video"), None)
        if vs is None:
            return np.empty((0, y1 - y0, x1 - x0, 3), dtype=np.float32)

        vs.thread_type = "AUTO"
        rate = vs.average_rate or vs.base_rate or vs.guessed_rate
        fps = float(rate) if rate and float(rate) > 0 else 30.0
        tb = float(vs.time_base) if vs.time_base else (1.0 / fps)

        duration_sec = 0.0
        if vs.duration and vs.time_base:
            duration_sec = float(vs.duration * vs.time_base)
        elif container.duration:
            duration_sec = float(container.duration) / float(av.time_base)

        win_start = float(start_sec) if has_start else 0.0
        win_end = float(end_sec) if has_end else duration_sec
        if duration_sec > 0.0:
            win_start = max(0.0, min(duration_sec, win_start))
            win_end = max(win_start, min(duration_sec, win_end)) if has_end else duration_sec
        win_dur = max(0.0, win_end - win_start)

        if not has_time_limit:
            if duration_sec > 0.5 and vs.time_base:
                for i in range(num_samples):
                    target_t = duration_sec * (i + 0.5) / float(num_samples)
                    target_ts = int(target_t / tb)
                    try:
                        container.seek(target_ts, stream=vs, backward=True, any_frame=False)
                    except av.AVError:
                        continue
                    for frame in container.decode(vs):
                        pts_key = frame.pts if frame.pts is not None else i
                        if pts_key in seen_pts and len(samples) > 0:
                            break
                        seen_pts.add(pts_key)
                        rgb = frame.to_ndarray(format="rgb24")
                        samples.append(rgb[y0:y1, x0:x1].astype(np.float32))
                        break
        else:
            # Khoảng ngắn (<= 12s): seek 1 lần tới win_start rồi giải mã tuần tự đúng trong [win_start, win_end]
            if win_dur <= 12.0 or duration_sec <= 0.0:
                if win_start > 0.0 and vs.time_base:
                    try:
                        container.seek(int(win_start / tb), stream=vs, backward=True, any_frame=False)
                    except av.AVError:
                        pass
                all_crops = []
                idx_seq = 0
                for frame in container.decode(vs):
                    t_sec = float(frame.pts * tb) if frame.pts is not None else (win_start + idx_seq / fps)
                    idx_seq += 1
                    if t_sec < win_start - 1e-3:
                        continue
                    if has_end and t_sec > win_end + 1e-3:
                        break
                    rgb = frame.to_ndarray(format="rgb24")
                    all_crops.append(rgb[y0:y1, x0:x1].astype(np.float32))
                    if len(all_crops) >= 360:
                        break
                if all_crops:
                    idxs = np.linspace(
                        0, len(all_crops) - 1, min(num_samples, len(all_crops)), dtype=int
                    )
                    samples = [all_crops[idx] for idx in idxs]
            elif vs.time_base:
                # Khoảng dài (> 12s): seek tới từng mốc target_t rồi tiến tới đúng frame >= target_t trong [win_start, win_end]
                for i in range(num_samples):
                    target_t = win_start + win_dur * (i + 0.5) / float(num_samples)
                    target_ts = int(target_t / tb)
                    try:
                        container.seek(target_ts, stream=vs, backward=True, any_frame=False)
                    except av.AVError:
                        continue
                    steps = 0
                    for frame in container.decode(vs):
                        steps += 1
                        t_sec = float(frame.pts * tb) if frame.pts is not None else target_t
                        if t_sec < target_t - 0.05 and steps < 150:
                            continue
                        if has_end and t_sec > win_end + 0.05:
                            break
                        pts_key = frame.pts if frame.pts is not None else i
                        if pts_key in seen_pts and len(samples) > 0:
                            break
                        seen_pts.add(pts_key)
                        rgb = frame.to_ndarray(format="rgb24")
                        samples.append(rgb[y0:y1, x0:x1].astype(np.float32))
                        break

        if len(samples) < 8:
            samples.clear()
            try:
                if has_start and win_start > 0.0 and vs.time_base:
                    container.seek(int(win_start / tb), stream=vs, backward=True, any_frame=False)
                else:
                    container.seek(0)
            except av.AVError:
                pass
            all_crops = []
            idx_seq = 0
            for frame in container.decode(vs):
                t_sec = float(frame.pts * tb) if frame.pts is not None else (idx_seq / fps)
                idx_seq += 1
                if has_start and t_sec < win_start - 1e-3:
                    continue
                if has_end and t_sec > win_end + 1e-3:
                    break
                rgb = frame.to_ndarray(format="rgb24")
                all_crops.append(rgb[y0:y1, x0:x1].astype(np.float32))
                if len(all_crops) >= 240:
                    break
            if all_crops:
                idxs = np.linspace(
                    0, len(all_crops) - 1, min(num_samples, len(all_crops)), dtype=int
                )
                samples = [all_crops[idx] for idx in idxs]

    if not samples:
        return np.empty((0, y1 - y0, x1 - x0, 3), dtype=np.float32)
    return np.stack(samples, axis=0)


def extract_auto_silhouette_and_alpha_from_stack(stack, box_rel, box_w, box_h):
    """
    Lõi toán học dùng chung cho cả watermark tĩnh và watermark động (từ stack patch đã căn chỉnh):
    - Tách mặt nạ ôm sát hình dáng logo (Auto-Silhouette Mask) bằng độ lệch nền cục bộ + nhất quán gradient.
    - Ước lượng bản đồ độ mờ alpha(u, v) <= 0.78 và màu logo W(u, v) để khử ngược Inverse Alpha Pre-Clean.
    Trả về từ điển tọa độ cục bộ theo hộp (box_h, box_w).
    """
    bx0, by0, bx1, by1 = [int(v) for v in box_rel]
    bw = max(1, int(box_w))
    bh = max(1, int(box_h))

    full_box_sil = np.ones((bh, bw), dtype=np.uint8)
    fallback_result = {
        "sil_box": full_box_sil,
        "silhouette_used": False,
        "coverage_pct": 100.0,
        "tight_rel_box": (0, 0, bw, bh),
        "alpha_box": None,
        "color_box": None,
        "alpha_W_box": None,
        "inv_denom_box": None,
        "residual_box": full_box_sil.copy(),
        "alpha_stats": {"active": False, "raw_mae": 0.0, "pre_mae": 0.0, "alpha_max": 0.0},
    }

    if stack is None or len(stack) < 6:
        return fallback_result

    patch_h, patch_w = int(stack.shape[1]), int(stack.shape[2])
    if by1 > patch_h or bx1 > patch_w or (by1 - by0) != bh or (bx1 - bx0) != bw:
        return fallback_result

    ring_mask = np.ones((patch_h, patch_w), dtype=bool)
    ring_mask[by0:by1, bx0:bx1] = False
    if ring_mask.any():
        temporal_std = float(np.median(np.std(stack[:, ring_mask, :], axis=0)))
        if temporal_std < 2.5:
            return fallback_result

    box_mask_u8 = np.zeros((patch_h, patch_w), dtype=np.uint8)
    box_mask_u8[by0:by1, bx0:bx1] = 255
    diffs = []
    for sample in stack:
        bg_est = cv2.inpaint(sample.astype(np.uint8), box_mask_u8, 10, cv2.INPAINT_TELEA).astype(
            np.float32
        )
        diffs.append(sample[by0:by1, bx0:bx1] - bg_est[by0:by1, bx0:bx1])
    diffs = np.stack(diffs, axis=0)
    med_diff = np.median(diffs, axis=0)
    abs_med_diff = np.linalg.norm(med_diff, axis=-1)

    gray_stack = np.mean(stack, axis=-1)
    gx_all = np.stack([cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) for g in gray_stack], axis=0)
    gy_all = np.stack([cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) for g in gray_stack], axis=0)
    grad_med_all = np.hypot(np.median(gx_all, axis=0), np.median(gy_all, axis=0))
    grad_med_box = grad_med_all[by0:by1, bx0:bx1]

    ring_grad_p95 = float(np.percentile(grad_med_all[ring_mask], 95)) if ring_mask.any() else 5.0
    th_abs = max(8.5, float(np.percentile(abs_med_diff, 68)))
    th_grad = max(8.0, ring_grad_p95 * 1.35)

    raw_sil = (abs_med_diff > th_abs) | (grad_med_box > th_grad)
    closed_sil = scipy.ndimage.binary_closing(raw_sil, structure=np.ones((5, 5)))
    labeled, num_feat = scipy.ndimage.label(closed_sil)

    clean_mask = np.zeros_like(raw_sil, dtype=bool)
    min_comp_area = max(10, int(bw * bh * 0.0012))
    for lbl in range(1, num_feat + 1):
        comp = labeled == lbl
        if comp.sum() >= min_comp_area and (
            float(abs_med_diff[comp].max()) > 15.0 or float(grad_med_box[comp].max()) > 14.0
        ):
            clean_mask |= comp

    clean_mask = scipy.ndimage.binary_fill_holes(clean_mask)
    tight_sil = scipy.ndimage.binary_dilation(clean_mask, iterations=2)
    coverage = float(tight_sil.mean())

    if coverage < 0.04 or coverage > 0.90:
        return fallback_result

    ys, xs = np.nonzero(tight_sil)
    rtx = int(xs.min())
    rty = int(ys.min())
    rtw = int(xs.max() - xs.min() + 1)
    rth = int(ys.max() - ys.min() + 1)

    full_sil_patch_u8 = np.zeros((patch_h, patch_w), dtype=np.uint8)
    full_sil_patch_u8[by0:by1, bx0:bx1] = (tight_sil.astype(np.uint8) * 255)
    bg_tight_list = []
    for sample in stack:
        bg_t = cv2.inpaint(
            sample.astype(np.uint8), full_sil_patch_u8, 5, cv2.INPAINT_TELEA
        ).astype(np.float32)
        bg_tight_list.append(bg_t[by0:by1, bx0:bx1])
    bg_tight = np.stack(bg_tight_list, axis=0)
    obs_box = stack[:, by0:by1, bx0:bx1, :]

    delta = np.median(obs_box - bg_tight, axis=0)
    med_bg = np.median(bg_tight, axis=0)
    W_init = np.where(delta >= 0.0, 255.0, 0.0).astype(np.float32)
    denom = np.maximum(25.0, np.abs(W_init - med_bg))
    alpha_box = np.clip(np.mean(np.abs(delta) / denom, axis=-1, keepdims=True), 0.0, 0.78)
    alpha_box = (
        scipy.ndimage.gaussian_filter(alpha_box[:, :, 0], sigma=0.75)[:, :, np.newaxis]
        * tight_sil[:, :, np.newaxis].astype(np.float32)
    )
    alpha_box = np.clip(alpha_box, 0.0, 0.78).astype(np.float32)

    W_refined = np.where(
        alpha_box > 0.03,
        np.clip(med_bg + delta / np.maximum(0.03, alpha_box), 0.0, 255.0),
        W_init,
    ).astype(np.float32)

    precleaned_samples = np.clip(
        (obs_box - alpha_box * W_refined) / np.maximum(0.22, 1.0 - alpha_box),
        0.0,
        255.0,
    )
    raw_mae = float(np.mean(np.abs(obs_box[:, tight_sil] - bg_tight[:, tight_sil])))
    pre_mae = float(np.mean(np.abs(precleaned_samples[:, tight_sil] - bg_tight[:, tight_sil])))
    alpha_max = float(alpha_box.max())

    alpha_active = alpha_max >= 0.04 and pre_mae < raw_mae * 0.92

    alpha_out = None
    color_out = None
    alpha_W_out = None
    inv_denom_out = None
    residual_box = tight_sil.astype(np.uint8)

    if alpha_active:
        alpha_out = alpha_box
        color_out = W_refined
        alpha_W_out = (alpha_box * W_refined).astype(np.float32)
        inv_denom_out = (1.0 / np.maximum(0.22, 1.0 - alpha_box)).astype(np.float32)

        per_pixel_pre_err = np.mean(np.abs(precleaned_samples - bg_tight), axis=(0, 3))
        core_residual = tight_sil & (
            (alpha_box[:, :, 0] >= 0.14) | (per_pixel_pre_err >= max(10.0, pre_mae * 1.15))
        )
        core_residual = scipy.ndimage.binary_dilation(core_residual, iterations=1) & tight_sil
        if core_residual.sum() < max(16, int(tight_sil.sum() * 0.15)):
            core_residual = scipy.ndimage.binary_erosion(tight_sil, iterations=1) | (
                alpha_box[:, :, 0] >= 0.08
            )
            core_residual = core_residual & tight_sil
        residual_box = core_residual.astype(np.uint8)

    return {
        "sil_box": tight_sil.astype(np.uint8),
        "silhouette_used": True,
        "coverage_pct": coverage * 100.0,
        "tight_rel_box": (rtx, rty, rtw, rth),
        "alpha_box": alpha_out,
        "color_box": color_out,
        "alpha_W_box": alpha_W_out,
        "inv_denom_box": inv_denom_out,
        "residual_box": residual_box,
        "alpha_stats": {
            "active": alpha_active,
            "raw_mae": raw_mae,
            "pre_mae": pre_mae,
            "alpha_max": alpha_max,
        },
    }


def extract_auto_silhouette_and_alpha(
    video_path, width, height, box, num_samples=44, start_sec=None, end_sec=None
):
    """
    Hạng mục 1 & 2 (tĩnh): lấy mẫu dọc video (hoặc bên trong [start_sec, end_sec]) rồi gọi
    extract_auto_silhouette_and_alpha_from_stack(...) và ánh xạ kết quả về hệ tọa độ khung hình đầy đủ.
    """
    bx, by, bw, bh = [int(v) for v in box]
    bx = max(0, min(width - 1, bx))
    by = max(0, min(height - 1, by))
    bw = max(1, min(width - bx, bw))
    bh = max(1, min(height - by, bh))

    ring_pad = 24
    ax0 = max(0, bx - ring_pad)
    ay0 = max(0, by - ring_pad)
    ax1 = min(width, bx + bw + ring_pad)
    ay1 = min(height, by + bh + ring_pad)
    by0, by1 = by - ay0, by - ay0 + bh
    bx0, bx1 = bx - ax0, bx - ax0 + bw

    stack = sample_roi_frames_fast(
        video_path,
        (ax0, ay0, ax1, ay1),
        num_samples=num_samples,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    box_res = extract_auto_silhouette_and_alpha_from_stack(stack, (bx0, by0, bx1, by1), bw, bh)

    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[by : by + bh, bx : bx + bw] = box_res["sil_box"]

    residual_mask_full = np.zeros((height, width), dtype=np.uint8)
    residual_mask_full[by : by + bh, bx : bx + bw] = box_res["residual_box"]

    alpha_full = None
    color_full = None
    if box_res["alpha_box"] is not None and box_res["color_box"] is not None:
        alpha_full = np.zeros((height, width, 1), dtype=np.float32)
        color_full = np.zeros((height, width, 3), dtype=np.float32)
        alpha_full[by : by + bh, bx : bx + bw, :] = box_res["alpha_box"]
        color_full[by : by + bh, bx : bx + bw, :] = box_res["color_box"]

    rtx, rty, rtw, rth = box_res["tight_rel_box"]
    return {
        "full_mask": full_mask,
        "silhouette_used": box_res["silhouette_used"],
        "coverage_pct": box_res["coverage_pct"],
        "tight_box": (bx + rtx, by + rty, rtw, rth),
        "alpha_full": alpha_full,
        "color_full": color_full,
        "residual_mask_full": residual_mask_full,
        "alpha_stats": box_res["alpha_stats"],
    }


def build_box_local_templates(box_sil_data, mask_dilation=4):
    """
    Tiền tính đúng 1 lần bộ mặt nạ cục bộ (flow_mask, dilated_mask, blend_alpha 3px, residual_u8)
    trên nền đệm mpad để đóng dấu tức thì (<0.02ms/frame) vào từng vị trí (x_t, y_t) của watermark động.
    """
    sil_box = box_sil_data["sil_box"].astype(np.uint8)
    bh, bw = sil_box.shape
    sil_used = bool(box_sil_data["silhouette_used"])

    if sil_used:
        flow_dil = 3
        inpaint_dil = 1
        core_iters = 0
        outer_iters = 3
    else:
        flow_dil = int(mask_dilation)
        inpaint_dil = int(mask_dilation)
        core_iters = max(1, int(mask_dilation) - 1)
        outer_iters = int(mask_dilation) + 3

    mpad = max(flow_dil, inpaint_dil, outer_iters) + 5
    canvas = np.zeros((bh + 2 * mpad, bw + 2 * mpad), dtype=np.uint8)
    canvas[mpad : mpad + bh, mpad : mpad + bw] = sil_box

    local_flow = (
        scipy.ndimage.binary_dilation(canvas, iterations=flow_dil).astype(np.float32)
        if flow_dil > 0
        else canvas.astype(np.float32)
    )
    local_dil = (
        scipy.ndimage.binary_dilation(canvas, iterations=inpaint_dil).astype(np.float32)
        if inpaint_dil > 0
        else canvas.astype(np.float32)
    )
    core_mask = (
        scipy.ndimage.binary_dilation(canvas, iterations=core_iters).astype(np.float32)
        if core_iters > 0
        else canvas.astype(np.float32)
    )
    outer_mask = scipy.ndimage.binary_dilation(canvas, iterations=outer_iters).astype(np.float32)
    blurred_mask = scipy.ndimage.gaussian_filter(local_dil, sigma=1.35).astype(np.float32)
    local_blend = (np.clip(np.maximum(core_mask, blurred_mask), 0.0, 1.0) * outer_mask)[
        :, :, np.newaxis
    ].astype(np.float32)

    residual_u8 = (box_sil_data["residual_box"].astype(np.uint8) * 255)
    return {
        "bw": bw,
        "bh": bh,
        "mpad": mpad,
        "tight_rel_box": box_sil_data["tight_rel_box"],
        "local_flow_mask": local_flow,
        "local_dilated_mask": local_dil,
        "local_blend_alpha": local_blend,
        "local_residual_u8": residual_u8,
        "has_residual": bool(np.any(residual_u8 > 0)),
        "alpha_W_box": box_sil_data["alpha_W_box"],
        "inv_denom_box": box_sil_data["inv_denom_box"],
        "silhouette_info": {
            "silhouette_used": sil_used,
            "coverage_pct": box_sil_data["coverage_pct"],
            "alpha_stats": box_sil_data["alpha_stats"],
        },
    }


def _stamp_array(dst, src, dst_x, dst_y, mode="max"):
    """Đóng dấu mảng src (2D hoặc 3D) vào dst tại (dst_x, dst_y) có cắt biên an toàn."""
    dh, dw = dst.shape[:2]
    sh, sw = src.shape[:2]
    x0 = max(0, int(dst_x))
    y0 = max(0, int(dst_y))
    x1 = min(dw, int(dst_x) + sw)
    y1 = min(dh, int(dst_y) + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0 = x0 - int(dst_x)
    sy0 = y0 - int(dst_y)
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)
    if mode == "max":
        dst[y0:y1, x0:x1] = np.maximum(dst[y0:y1, x0:x1], src[sy0:sy1, sx0:sx1])
    else:
        dst[y0:y1, x0:x1] = src[sy0:sy1, sx0:sx1]


def _apply_local_inverse_alpha(roi_uint8, local_tmpl, rel_x, rel_y):
    """Áp dụng Inverse Alpha Pre-Clean cục bộ tại (rel_x, rel_y) bên trong roi_uint8."""
    alpha_W = local_tmpl["alpha_W_box"]
    inv_denom = local_tmpl["inv_denom_box"]
    if alpha_W is None or inv_denom is None:
        return roi_uint8

    rh, rw = roi_uint8.shape[:2]
    bh, bw = local_tmpl["bh"], local_tmpl["bw"]
    x0 = max(0, int(rel_x))
    y0 = max(0, int(rel_y))
    x1 = min(rw, int(rel_x) + bw)
    y1 = min(rh, int(rel_y) + bh)
    if x1 <= x0 or y1 <= y0:
        return roi_uint8

    sx0 = x0 - int(rel_x)
    sy0 = y0 - int(rel_y)
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    out = roi_uint8.copy()
    sub = out[y0:y1, x0:x1].astype(np.float32)
    pre = (sub - alpha_W[sy0:sy1, sx0:sx1]) * inv_denom[sy0:sy1, sx0:sx1]
    out[y0:y1, x0:x1] = np.clip(pre + 0.5, 0.0, 255.0).astype(np.uint8)
    return out


def _normalize_boxes_and_time_ranges(box, boxes, time_ranges, width, height):
    """
    Chuẩn hóa song song danh sách hộp watermark và khoảng giây [(start_sec, end_sec), ...].
    - Giá trị < 0 (ví dụ -1.0) được chuyển về None (không giới hạn đầu/cuối).
    - Chỉ loại trùng khi trùng cả tọa độ lẫn khoảng giây (cho phép cùng tọa độ ở 2 khoảng giây khác nhau).
    """
    raw = []
    if boxes is not None:
        if (
            isinstance(boxes, (list, tuple))
            and len(boxes) == 4
            and all(isinstance(v, (int, float)) for v in boxes)
        ):
            raw = [boxes]
        else:
            raw = list(boxes)
    elif box is not None:
        if (
            isinstance(box, (list, tuple))
            and len(box) == 4
            and all(isinstance(v, (int, float)) for v in box)
        ):
            raw = [box]
        else:
            raw = list(box)

    raw_ranges = list(time_ranges) if time_ranges is not None else []
    normalized_boxes = []
    normalized_ranges = []
    seen = set()

    for idx, b in enumerate(raw):
        bx, by, bw, bh = [int(v) for v in b]
        bx = max(0, min(width - 1, bx))
        by = max(0, min(height - 1, by))
        bw = max(1, min(width - bx, bw))
        bh = max(1, min(height - by, bh))

        s_sec, e_sec = None, None
        if idx < len(raw_ranges) and raw_ranges[idx] is not None:
            s_raw, e_raw = float(raw_ranges[idx][0]), float(raw_ranges[idx][1])
            if not math.isfinite(s_raw) or not math.isfinite(e_raw):
                raise ValueError(f"Khoảng thời gian vùng #{idx + 1} không hợp lệ.")
            s_sec = None if s_raw < 0.0 else s_raw
            e_sec = None if e_raw < 0.0 else e_raw
            s_eff = 0.0 if s_sec is None else s_sec
            if e_sec is not None and e_sec <= s_eff:
                raise ValueError(
                    f"Khoảng thời gian vùng #{idx + 1} không hợp lệ: giây kết thúc ({e_sec:.2f}s) "
                    f"phải lớn hơn giây bắt đầu ({s_eff:.2f}s)."
                )

        key = (
            (bx, by, bw, bh),
            None if s_sec is None else round(s_sec, 4),
            None if e_sec is None else round(e_sec, 4),
        )
        if key not in seen:
            seen.add(key)
            normalized_boxes.append([bx, by, bw, bh])
            normalized_ranges.append((s_sec, e_sec))

    return normalized_boxes, normalized_ranges


def _normalize_boxes(box, boxes, width, height):
    """Chuẩn hóa đầu vào box đơn hoặc danh sách boxes thành danh sách hộp hợp lệ đã loại trùng."""
    norm_boxes, _ = _normalize_boxes_and_time_ranges(box, boxes, None, width, height)
    return norm_boxes


def _format_time_label(sec):
    """Định dạng số giây sang dạng mm:ss hoặc mm:ss.d gọn gàng cho log tiếng Việt."""
    sec = max(0.0, float(sec))
    total_int = int(sec)
    frac = sec - total_int
    mins, secs = divmod(total_int, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        base = f"{hours:02d}:{mins:02d}:{secs:02d}"
    else:
        base = f"{mins:02d}:{secs:02d}"
    if frac >= 0.05:
        tenths = int(round(frac * 10))
        if tenths >= 10:
            return _format_time_label(total_int + 1)
        return f"{base}.{tenths}"
    return base


def _resolve_frame_ranges(time_ranges_sec, total_frames, fps):
    """
    Chuyển danh sách [(start_sec, end_sec), ...] sang danh sách khoảng khung hình inclusive
    [{"start_sec", "end_sec", "start_f", "end_f", "unbounded"}, ...] và cờ has_any_limit.
    """
    eff_fps = float(fps) if (fps and fps > 0) else 30.0
    resolved = []
    has_any_limit = False

    for s_sec, e_sec in time_ranges_sec:
        unbounded = (s_sec is None and e_sec is None)
        if not unbounded:
            has_any_limit = True
        start_f = 0 if s_sec is None else max(0, int(round(s_sec * eff_fps)))
        if e_sec is None:
            end_f = None
        else:
            end_f = int(round(e_sec * eff_fps))
            if total_frames > 0:
                max_f = total_frames - 1
                if start_f > max_f:
                    start_f = total_frames
                    end_f = max_f
                else:
                    end_f = max(start_f, min(max_f, end_f))
            else:
                end_f = max(start_f, end_f)
        if total_frames > 0 and end_f is None and start_f > total_frames - 1:
            start_f = total_frames
            end_f = total_frames - 1

        resolved.append(
            {
                "start_sec": s_sec,
                "end_sec": e_sec,
                "start_f": start_f,
                "end_f": end_f,  # inclusive; None = không giới hạn cuối (tới EOF)
                "unbounded": unbounded,
            }
        )

    return resolved, has_any_limit


def _log_time_ranges(frame_ranges, total_frames):
    """In nhật ký tiếng Việt rõ ràng khoảng giây và số khung hình áp dụng / bỏ qua cho từng vùng."""
    for idx, r in enumerate(frame_ranges):
        if r["unbounded"]:
            if total_frames > 0:
                print(
                    f"[TimeRange] Vùng #{idx + 1}: áp dụng Toàn video ({total_frames}/{total_frames} khung hình).",
                    flush=True,
                )
            else:
                print(f"[TimeRange] Vùng #{idx + 1}: áp dụng Toàn video.", flush=True)
            continue

        s_lbl = _format_time_label(r["start_sec"]) if r["start_sec"] is not None else "00:00"
        e_lbl = _format_time_label(r["end_sec"]) if r["end_sec"] is not None else "Hết"
        if total_frames > 0:
            eff_end = (total_frames - 1) if r["end_f"] is None else min(total_frames - 1, r["end_f"])
            active_n = max(0, eff_end - r["start_f"] + 1) if r["start_f"] < total_frames else 0
            skip_n = max(0, total_frames - active_n)
            print(
                f"[TimeRange] Vùng #{idx + 1}: áp dụng {s_lbl}–{e_lbl} "
                f"({active_n}/{total_frames} khung hình); bỏ qua {skip_n} khung hình sạch.",
                flush=True,
            )
        else:
            print(f"[TimeRange] Vùng #{idx + 1}: áp dụng {s_lbl}–{e_lbl}.", flush=True)


def _build_timeline_segments(frame_ranges, total_frames):
    """
    Chia dòng thời gian theo các mốc ranh giới start_f và end_f + 1 của các vùng tĩnh
    thành danh sách [(seg_start, seg_end, active_box_indices), ...] (seg_end=None nghĩa là tới EOF).
    Mỗi đoạn có tập active_box_indices hoàn toàn bất biến.
    """
    bounds = {0}
    for r in frame_ranges:
        sf = r["start_f"]
        ef = r["end_f"]
        if total_frames > 0:
            if 0 <= sf <= total_frames:
                bounds.add(sf)
            if ef is not None:
                eb = ef + 1
                if 0 <= eb <= total_frames:
                    bounds.add(eb)
        else:
            if sf >= 0:
                bounds.add(sf)
            if ef is not None and ef >= 0:
                bounds.add(ef + 1)

    if total_frames > 0:
        bounds.add(total_frames)

    sorted_b = sorted(bounds)
    segments = []
    for i in range(len(sorted_b) - 1):
        a, b = sorted_b[i], sorted_b[i + 1]
        if b <= a:
            continue
        active = [
            idx
            for idx, r in enumerate(frame_ranges)
            if r["start_f"] <= a and (r["end_f"] is None or a <= r["end_f"])
        ]
        segments.append((a, b, active))

    # Nếu chưa rõ total_frames hoặc stream có khung hình dư sau total_frames, thêm đoạn mở cuối
    last_b = sorted_b[-1]
    tail_active = [
        idx
        for idx, r in enumerate(frame_ranges)
        if r["start_f"] <= last_b and (r["end_f"] is None or last_b <= r["end_f"])
    ]
    if total_frames <= 0:
        segments.append((last_b, None, tail_active))

    return segments, tail_active


def build_roi_masks(
    width,
    height,
    box=None,
    mask_path=None,
    mask_dilation=4,
    video_path=None,
    auto_silhouette=True,
    num_samples=44,
    start_sec=None,
    end_sec=None,
):
    """
    Xây dựng vùng ROI (rx, ry, rw, rh), mặt nạ cho ProPainter, mặt nạ feather (3px),
    và bản đồ Inverse Alpha Pre-Clean (nếu phát hiện watermark bán trong suốt).
    """
    full_mask = None
    alpha_full = None
    color_full = None
    residual_mask_full = None
    silhouette_info = {
        "silhouette_used": False,
        "coverage_pct": 100.0,
        "alpha_stats": {"active": False, "raw_mae": 0.0, "pre_mae": 0.0, "alpha_max": 0.0},
    }

    custom_mask_exists = bool(mask_path and Path(mask_path).is_file())

    if auto_silhouette and video_path is not None and box is not None and not custom_mask_exists:
        sil_data = extract_auto_silhouette_and_alpha(
            video_path,
            width,
            height,
            box,
            num_samples=num_samples,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        full_mask = sil_data["full_mask"]
        bx, by, bw, bh = sil_data["tight_box"]
        alpha_full = sil_data["alpha_full"]
        color_full = sil_data["color_full"]
        residual_mask_full = sil_data["residual_mask_full"]
        silhouette_info = {
            "silhouette_used": sil_data["silhouette_used"],
            "coverage_pct": sil_data["coverage_pct"],
            "alpha_stats": sil_data["alpha_stats"],
        }
    else:
        if custom_mask_exists:
            mask_img = Image.open(str(mask_path)).convert("L")
            if mask_img.size != (width, height):
                mask_img = mask_img.resize((width, height), Image.NEAREST)
            full_mask = (np.array(mask_img, dtype=np.uint8) > 10).astype(np.uint8)

        if box is not None:
            bx, by, bw, bh = [int(v) for v in box]
            bx = max(0, min(width - 1, bx))
            by = max(0, min(height - 1, by))
            bw = max(1, min(width - bx, bw))
            bh = max(1, min(height - by, bh))
            if full_mask is None:
                full_mask = np.zeros((height, width), dtype=np.uint8)
                full_mask[by : by + bh, bx : bx + bw] = 1
        elif full_mask is not None:
            ys, xs = np.nonzero(full_mask)
            if len(xs) == 0 or len(ys) == 0:
                raise ValueError("Tệp mask không có vùng trắng (watermark) nào để xóa.")
            bx = int(xs.min())
            by = int(ys.min())
            bw = int(xs.max() - bx + 1)
            bh = int(ys.max() - by + 1)
        else:
            raise ValueError("Cần cung cấp tọa độ --box hoặc tệp --mask để xác định vùng watermark.")
        residual_mask_full = full_mask.copy()

    rx, ry, rw, rh = compute_roi_box(width, height, bx, by, bw, bh)
    roi_mask_binary = full_mask[ry : ry + rh, rx : rx + rw].astype(np.uint8)
    roi_residual_binary = residual_mask_full[ry : ry + rh, rx : rx + rw].astype(np.uint8)

    if silhouette_info["silhouette_used"]:
        flow_dil = 3
        inpaint_dil = 1
        core_iters = 0
        outer_iters = 3
    else:
        flow_dil = mask_dilation
        inpaint_dil = mask_dilation
        core_iters = max(1, mask_dilation - 1)
        outer_iters = mask_dilation + 3

    if flow_dil > 0:
        flow_mask_np = scipy.ndimage.binary_dilation(
            roi_mask_binary, iterations=flow_dil
        ).astype(np.float32)
    else:
        flow_mask_np = roi_mask_binary.astype(np.float32)

    if inpaint_dil > 0:
        mask_dilated_np = scipy.ndimage.binary_dilation(
            roi_mask_binary, iterations=inpaint_dil
        ).astype(np.float32)
    else:
        mask_dilated_np = roi_mask_binary.astype(np.float32)

    if core_iters > 0:
        core_mask = scipy.ndimage.binary_dilation(
            roi_mask_binary, iterations=core_iters
        ).astype(np.float32)
    else:
        core_mask = roi_mask_binary.astype(np.float32)

    outer_mask = scipy.ndimage.binary_dilation(
        roi_mask_binary, iterations=outer_iters
    ).astype(np.float32)
    blurred_mask = scipy.ndimage.gaussian_filter(mask_dilated_np, sigma=1.35).astype(np.float32)
    blend_alpha = np.clip(np.maximum(core_mask, blurred_mask), 0.0, 1.0) * outer_mask
    blend_alpha = blend_alpha[:, :, np.newaxis].astype(np.float32)

    alpha_params = None
    if alpha_full is not None and color_full is not None:
        alpha_roi = alpha_full[ry : ry + rh, rx : rx + rw, :]
        color_roi = color_full[ry : ry + rh, rx : rx + rw, :]
        alpha_params = {
            "alpha_W": (alpha_roi * color_roi).astype(np.float32),
            "inv_denom": (1.0 / np.maximum(0.22, 1.0 - alpha_roi)).astype(np.float32),
        }

    return {
        "roi_box": (rx, ry, rw, rh),
        "flow_mask_np": flow_mask_np,
        "mask_dilated_np": mask_dilated_np,
        "blend_alpha": blend_alpha,
        "roi_residual_u8": (roi_residual_binary * 255).astype(np.uint8),
        "alpha_params": alpha_params,
        "silhouette_info": silhouette_info,
    }


def _build_roi_masks_parallel(kwargs_list):
    """
    Chạy build_roi_masks cho nhiều vùng song song trên CPU (giải mã mẫu PyAV, cv2.inpaint, numpy/scipy
    phần lớn nhả GIL). Thứ tự kết quả giữ đúng thứ tự vùng; lỗi của bất kỳ vùng nào được ném lại.
    """
    if len(kwargs_list) <= 1:
        return [build_roi_masks(**kw) for kw in kwargs_list]
    workers = max(1, min(len(kwargs_list), os.cpu_count() or 1, 8))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lunamedia-mask") as pool:
        return list(pool.map(lambda kw: build_roi_masks(**kw), kwargs_list))


def apply_inverse_alpha_preclean(roi_uint8, alpha_params):
    """Khử ngược lớp watermark bán trong suốt: I_pre = clip((I_obs - alpha*W) / (1 - alpha), 0, 255)."""
    if alpha_params is None:
        return roi_uint8
    pre = (roi_uint8.astype(np.float32) - alpha_params["alpha_W"]) * alpha_params["inv_denom"]
    return np.clip(pre + 0.5, 0.0, 255.0).astype(np.uint8)


def _timed_on_main_thread(stage_name):
    """Decorator: cộng thời gian hàm vào _PERF[stage_name] khi gọi từ luồng chính (luồng phụ chạy chồng lấp nên không tính)."""

    def deco(fn):
        def wrapper(*args, **kwargs):
            if threading.current_thread() is not threading.main_thread():
                return fn(*args, **kwargs)
            with _PERF.stage(stage_name):
                return fn(*args, **kwargs)

        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        wrapper.__wrapped__ = fn
        return wrapper

    return deco


@_timed_on_main_thread("cpu")
def detect_scene_cuts(full_frames, abs_thresh=35.0, ratio_thresh=3.5):
    """
    Shot-Aware / Scene-Cut Detection:
    Phát hiện chỉ số khung hình bắt đầu cảnh mới (scene cut) trong danh sách khung hình.
    Trả về danh sách các chỉ số s (1 <= s < len(full_frames)) nơi có chuyển cảnh đột ngột.
    """
    n = len(full_frames)
    if n < 2:
        return []

    thumbs = [frame[::8, ::8].astype(np.float32) for frame in full_frames]
    diffs = np.array(
        [float(np.mean(np.abs(thumbs[i + 1] - thumbs[i]))) for i in range(n - 1)],
        dtype=np.float32,
    )

    cuts = []
    window = 15
    for i in range(n - 1):
        d = float(diffs[i])
        if d <= abs_thresh:
            continue
        lo = max(0, i - window)
        hi = min(n - 1, i + window + 1)
        neighbors = np.concatenate([diffs[lo:i], diffs[i + 1 : hi]])
        local_med = float(np.median(neighbors)) if len(neighbors) > 0 else 1.0
        if d > ratio_thresh * max(1.0, local_med):
            cuts.append(i + 1)

    return cuts


def get_ref_index(mid_neighbor_id, neighbor_ids, length, ref_stride=10, ref_num=-1):
    ref_index = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref_index.append(i)
    else:
        start_idx = max(0, mid_neighbor_id - ref_stride * (ref_num // 2))
        end_idx = min(length, mid_neighbor_id + ref_stride * (ref_num // 2))
        for i in range(start_idx, end_idx, ref_stride):
            if i not in neighbor_ids:
                if len(ref_index) > ref_num:
                    break
                ref_index.append(i)
    return ref_index


def patch_propainter_for_speed(model):
    """
    Tối ưu 3 (Runtime monkey-patch, không sửa tệp mã nguồn gốc trong ProPainter/):
    1. Thay phép nhân Q @ K^T -> softmax -> @ V thủ công trong SparseWindowAttention.forward
       bằng F.scaled_dot_product_attention (PyTorch 2.6 Flash/Memory-Efficient SDPA).
    2. Cache tensor nghịch đảo normalizer trong FusionFeedForward.forward theo (output_size, dtype, device)
       để loại bỏ >4.000 lần gọi F.fold(x.new_ones(...)) thừa.
    """
    import torch
    import torch.nn.functional as F
    from model.modules.sparse_transformer import (
        FusionFeedForward,
        SparseWindowAttention,
        window_partition,
    )

    def _sdpa_window_attention_forward(self, x, mask=None, T_ind=None, attn_mask=None):
        b, t, h, w, c = x.shape
        w_h, w_w = self.window_size[0], self.window_size[1]
        c_head = c // self.n_head
        n_wh = math.ceil(h / w_h)
        n_ww = math.ceil(w / w_w)
        new_h = n_wh * w_h
        new_w = n_ww * w_w
        pad_r = new_w - w
        pad_b = new_h - h
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b, 0, 0), mode="constant", value=0)
            mask = F.pad(mask, (0, 0, 0, pad_r, 0, pad_b, 0, 0), mode="constant", value=0)

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        n_win = n_wh * n_ww
        win_q = window_partition(q.contiguous(), self.window_size, self.n_head).view(
            b, n_win, self.n_head, t, w_h * w_w, c_head
        )
        win_k = window_partition(k.contiguous(), self.window_size, self.n_head).view(
            b, n_win, self.n_head, t, w_h * w_w, c_head
        )
        win_v = window_partition(v.contiguous(), self.window_size, self.n_head).view(
            b, n_win, self.n_head, t, w_h * w_w, c_head
        )

        if any(i > 0 for i in self.expand_size):
            ex0, ex1 = self.expand_size[0], self.expand_size[1]
            k_tl, v_tl = torch.roll(k, (-ex0, -ex1), (2, 3)), torch.roll(v, (-ex0, -ex1), (2, 3))
            k_tr, v_tr = torch.roll(k, (-ex0, ex1), (2, 3)), torch.roll(v, (-ex0, ex1), (2, 3))
            k_bl, v_bl = torch.roll(k, (ex0, -ex1), (2, 3)), torch.roll(v, (ex0, -ex1), (2, 3))
            k_br, v_br = torch.roll(k, (ex0, ex1), (2, 3)), torch.roll(v, (ex0, ex1), (2, 3))

            k_wins = [
                window_partition(a, self.window_size, self.n_head).view(
                    b, n_win, self.n_head, t, w_h * w_w, c_head
                )
                for a in (k_tl, k_tr, k_bl, k_br)
            ]
            v_wins = [
                window_partition(a, self.window_size, self.n_head).view(
                    b, n_win, self.n_head, t, w_h * w_w, c_head
                )
                for a in (v_tl, v_tr, v_bl, v_br)
            ]
            rool_k = torch.cat(k_wins, 4).contiguous()[:, :, :, :, self.valid_ind_rolled]
            rool_v = torch.cat(v_wins, 4).contiguous()[:, :, :, :, self.valid_ind_rolled]
            roll_n = rool_k.shape[4]
            rool_k = rool_k.view(b, n_win, self.n_head, t, roll_n, c_head)
            rool_v = rool_v.view(b, n_win, self.n_head, t, roll_n, c_head)
            win_k = torch.cat((win_k, rool_k), dim=4)
            win_v = torch.cat((win_v, rool_v), dim=4)

        if self.pooling_token:
            pool_x = self.pool_layer(x.view(b * t, new_h, new_w, c).permute(0, 3, 1, 2))
            _, _, p_h, p_w = pool_x.shape
            pool_x = pool_x.permute(0, 2, 3, 1).view(b, t, p_h, p_w, c)

            pool_k = (
                self.key(pool_x)
                .unsqueeze(1)
                .expand(b, n_win, t, p_h, p_w, c)
                .reshape(b, n_win, t, p_h * p_w, self.n_head, c_head)
                .permute(0, 1, 4, 2, 3, 5)
                .contiguous()
            )
            pool_v = (
                self.value(pool_x)
                .unsqueeze(1)
                .expand(b, n_win, t, p_h, p_w, c)
                .reshape(b, n_win, t, p_h * p_w, self.n_head, c_head)
                .permute(0, 1, 4, 2, 3, 5)
                .contiguous()
            )
            win_k = torch.cat((win_k, pool_k), dim=4)
            win_v = torch.cat((win_v, pool_v), dim=4)

        out = torch.zeros_like(win_q)
        l_t = mask.size(1)
        mask_pooled = self.max_pool(mask.view(b * l_t, new_h, new_w)).view(b, l_t, n_win)
        mask_sum = torch.sum(mask_pooled, dim=1)
        t_sel_idx = T_ind.view(-1) if T_ind is not None else None
        ww_area = w_h * w_w

        for i in range(b):
            mask_ind_i = mask_sum[i].nonzero(as_tuple=False).view(-1)
            mask_n = int(mask_ind_i.numel())
            if mask_n > 0:
                win_q_t = win_q[i, mask_ind_i].view(mask_n, self.n_head, t * ww_area, c_head)
                win_k_t = win_k[i, mask_ind_i]
                win_v_t = win_v[i, mask_ind_i]
                if t_sel_idx is not None:
                    win_k_t = win_k_t[:, :, t_sel_idx].reshape(mask_n, self.n_head, -1, c_head)
                    win_v_t = win_v_t[:, :, t_sel_idx].reshape(mask_n, self.n_head, -1, c_head)
                else:
                    win_k_t = win_k_t.reshape(mask_n, self.n_head, -1, c_head)
                    win_v_t = win_v_t.reshape(mask_n, self.n_head, -1, c_head)

                y_t = F.scaled_dot_product_attention(win_q_t, win_k_t, win_v_t, dropout_p=0.0)
                out[i, mask_ind_i] = y_t.view(mask_n, self.n_head, t, ww_area, c_head)

            unmask_ind_i = (mask_sum[i] == 0).nonzero(as_tuple=False).view(-1)
            unmask_n = int(unmask_ind_i.numel())
            if unmask_n > 0:
                win_q_s = win_q[i, unmask_ind_i].reshape(
                    unmask_n * self.n_head, t, ww_area, c_head
                )
                win_k_s = win_k[i, unmask_ind_i, :, :, :ww_area].reshape(
                    unmask_n * self.n_head, t, ww_area, c_head
                )
                win_v_s = win_v[i, unmask_ind_i, :, :, :ww_area].reshape(
                    unmask_n * self.n_head, t, ww_area, c_head
                )
                y_s = F.scaled_dot_product_attention(win_q_s, win_k_s, win_v_s, dropout_p=0.0)
                out[i, unmask_ind_i] = y_s.view(unmask_n, self.n_head, t, ww_area, c_head)

        out = out.view(b, n_wh, n_ww, self.n_head, t, w_h, w_w, c_head)
        out = out.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous().view(b, t, new_h, new_w, c)
        if pad_r > 0 or pad_b > 0:
            out = out[:, :, :h, :w, :]

        return self.proj_drop(self.proj(out))

    def _cached_fusion_ffn_forward(self, x, output_size):
        out_key = (tuple(output_size), x.dtype, x.device)
        cache = getattr(self, "_lunamedia_norm_cache", None)
        if cache is None:
            cache = {}
            self._lunamedia_norm_cache = cache

        cached = cache.get(out_key)
        if cached is None:
            n_vecs = 1
            for i, d in enumerate(self.t2t_params["kernel_size"]):
                n_vecs *= int(
                    (
                        output_size[i]
                        + 2 * self.t2t_params["padding"][i]
                        - (d - 1)
                        - 1
                    )
                    / self.t2t_params["stride"][i]
                    + 1
                )
            ones = torch.ones((1, self.kernel_shape, n_vecs), dtype=x.dtype, device=x.device)
            normalizer = F.fold(
                ones,
                output_size=output_size,
                kernel_size=self.t2t_params["kernel_size"],
                padding=self.t2t_params["padding"],
                stride=self.t2t_params["stride"],
            )
            inv_normalizer = (1.0 / normalizer).contiguous()
            cached = (n_vecs, inv_normalizer)
            cache[out_key] = cached

        n_vecs, inv_normalizer = cached
        x = self.fc1(x)
        b, n, c = x.size()
        x = F.fold(
            x.view(-1, n_vecs, c).permute(0, 2, 1),
            output_size=output_size,
            kernel_size=self.t2t_params["kernel_size"],
            padding=self.t2t_params["padding"],
            stride=self.t2t_params["stride"],
        )
        x = F.unfold(
            x * inv_normalizer,
            kernel_size=self.t2t_params["kernel_size"],
            padding=self.t2t_params["padding"],
            stride=self.t2t_params["stride"],
        ).permute(0, 2, 1).contiguous().view(b, n, c)
        return self.fc2(x)

    patched_attn = 0
    patched_ffn = 0
    for mod in model.modules():
        if isinstance(mod, SparseWindowAttention):
            mod.forward = types.MethodType(_sdpa_window_attention_forward, mod)
            patched_attn += 1
        elif isinstance(mod, FusionFeedForward):
            mod.forward = types.MethodType(_cached_fusion_ffn_forward, mod)
            patched_ffn += 1

    return patched_attn, patched_ffn


def compute_bidirectional_raft_fast(
    fix_raft, frames_fp32, iters=6, use_half=True, enc_dec_batch_pixels=2_000_000
):
    """
    Tối ưu 2 (Single-Pass Shared RAFT fnet/cnet) + Pha 3 (MemFOF-Style Coarse-to-Fine 0.5x Flow cho ROI lớn):
    - Khi ROI lớn (h * w > 180_000 hoặc max(h, w) > 384), tự động hạ mẫu 0.5x (bội số 8, tối thiểu 64px)
      để giảm ~4x VRAM correlation volume & tăng tốc ~3x, sau đó nội suy bilinear về (h, w) kèm nhân tỷ lệ flow.
    - Chạy fnet đúng 1 lần/frame (thay vì 4 lần) và cnet đúng 1 lần/frame (thay vì 2 lần).
    - Ghép cặp tiến (t -> t+1) và lùi (t+1 -> t) vào cùng batch GPU (2 * cur_m) để chạy CorrBlock + GRU.
    """
    import torch
    import torch.nn.functional as F
    from RAFT.corr import AlternateCorrBlock, CorrBlock
    from RAFT.utils.utils import coords_grid, upflow8

    b, l_t, c, orig_h, orig_w = frames_fp32.size()
    if b != 1 or l_t < 2:
        return fix_raft(frames_fp32, iters=iters)

    raft_net = fix_raft.fix_raft
    device = frames_fp32.device
    use_autocast = bool(use_half and device.type == "cuda")
    frames_flat = frames_fp32[0].contiguous()  # (T, 3, H, W)

    # Pha 3: Coarse-to-Fine 0.5x Optical Flow cho ROI lớn (vd banner 956x315 trên video 1080x1920)
    use_coarse = (orig_h * orig_w > 180_000 or max(orig_h, orig_w) > 384) and orig_h >= 128 and orig_w >= 128
    h, w = orig_h, orig_w
    if use_coarse:
        h_small = max(64, ((orig_h // 2 + 4) // 8) * 8)
        w_small = max(64, ((orig_w // 2 + 4) // 8) * 8)
        if h_small < orig_h or w_small < orig_w:
            shape_key = (orig_w, orig_h, w_small, h_small)
            if shape_key not in _LOGGED_COARSE_FLOW_SHAPES:
                _LOGGED_COARSE_FLOW_SHAPES.add(shape_key)
                print(
                    f"[Flow] Coarse-to-Fine 0.5x RAFT cho ROI lớn {orig_w}x{orig_h} -> "
                    f"{w_small}x{h_small} (giảm ~4x VRAM).",
                    flush=True,
                )
            frames_flat = F.interpolate(
                frames_flat, size=(h_small, w_small), mode="bilinear", align_corners=False
            ).contiguous()
            h, w = h_small, w_small
        else:
            use_coarse = False

    hdim = raft_net.hidden_dim
    cdim = raft_net.context_dim

    # Trích xuất đặc trưng fnet & cnet đúng 1 lần cho toàn bộ T khung hình (batch theo enc_dec_batch_pixels)
    batch_px = max(500_000, int(enc_dec_batch_pixels or 2_000_000))
    enc_bs = max(4, int(batch_px // max(1, h * w)))
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_autocast):
        if l_t <= enc_bs:
            all_fmaps = raft_net.fnet(frames_flat)
            all_cnet = raft_net.cnet(frames_flat)
        else:
            all_fmaps = torch.cat(
                [raft_net.fnet(frames_flat[i : i + enc_bs]) for i in range(0, l_t, enc_bs)],
                dim=0,
            )
            all_cnet = torch.cat(
                [raft_net.cnet(frames_flat[i : i + enc_bs]) for i in range(0, l_t, enc_bs)],
                dim=0,
            )

    all_fmaps = all_fmaps.float()
    all_net, all_inp = torch.split(all_cnet, [hdim, cdim], dim=1)
    all_net = torch.tanh(all_net)
    all_inp = torch.relu(all_inp)

    max_side = max(h, w)
    if max_side <= 256:
        pair_chunk = 50
    elif max_side <= 512:
        pair_chunk = 20
    elif max_side <= 720:
        pair_chunk = 8
    else:
        pair_chunk = 4

    num_pairs = l_t - 1
    flows_f_list = []
    flows_b_list = []
    corr_cls = AlternateCorrBlock if raft_net.args.alternate_corr else CorrBlock

    for start in range(0, num_pairs, pair_chunk):
        end = min(num_pairs, start + pair_chunk)
        cur_m = end - start

        # Batch gộp: [:cur_m] là cặp tiến (i -> i+1), [cur_m:] là cặp lùi (i+1 -> i)
        fmap1 = torch.cat([all_fmaps[start:end], all_fmaps[start + 1 : end + 1]], dim=0)
        fmap2 = torch.cat([all_fmaps[start + 1 : end + 1], all_fmaps[start:end]], dim=0)
        net = torch.cat([all_net[start:end], all_net[start + 1 : end + 1]], dim=0)
        inp = torch.cat([all_inp[start:end], all_inp[start + 1 : end + 1]], dim=0)

        corr_fn = corr_cls(fmap1, fmap2, radius=raft_net.args.corr_radius)
        coords0 = coords_grid(2 * cur_m, h // 8, w // 8).to(device)
        coords1 = coords0.clone()

        up_mask = None
        for _ in range(iters):
            corr = corr_fn(coords1)
            flow = coords1 - coords0
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_autocast):
                net, up_mask, delta_flow = raft_net.update_block(net, inp, corr, flow)
            coords1 = coords1 + delta_flow

        if up_mask is None:
            flow_up = upflow8(coords1 - coords0)
        else:
            flow_up = raft_net.upsample_flow(coords1 - coords0, up_mask)

        flows_f_list.append(flow_up[:cur_m])
        flows_b_list.append(flow_up[cur_m:])

    gt_flows_f = torch.cat(flows_f_list, dim=0)
    gt_flows_b = torch.cat(flows_b_list, dim=0)

    if use_coarse and (h != orig_h or w != orig_w):
        scale_x = float(orig_w) / float(w)
        scale_y = float(orig_h) / float(h)
        gt_flows_f = F.interpolate(gt_flows_f, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        gt_flows_b = F.interpolate(gt_flows_b, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        gt_flows_f[:, 0].mul_(scale_x)
        gt_flows_f[:, 1].mul_(scale_y)
        gt_flows_b[:, 0].mul_(scale_x)
        gt_flows_b[:, 1].mul_(scale_y)

    return gt_flows_f.unsqueeze(0), gt_flows_b.unsqueeze(0)


class _CudaDoubleStreamContext:
    """
    Pha 1 (Double-Buffered CUDA Streams + Pinned Memory):
    - transfer_stream (Stream phụ chuyên DMA): nạp trước H2D (chunk/shot k+1) & kéo kết quả D2H qua Pinned Memory.
    - compute_stream (Default CUDA Stream): chạy ProPainter (RAFT + Flow + Transformer + Decoder) toàn tải GPU
      an toàn với mọi kernel cuDNN/DCN/torchvision trên Windows WDDM.
    - Tự tắt sạch khi gặp OOM (disable_on_oom) để giảm đỉnh VRAM.
    """

    def __init__(self, device, use_pinned_memory=False, cuda_streams=1):
        import torch

        self.device = device
        self.is_cuda = bool(device is not None and getattr(device, "type", "") == "cuda")
        self.use_pinned = bool(self.is_cuda and use_pinned_memory)
        self.enabled = bool(self.is_cuda and int(cuda_streams or 0) >= 2)
        self.transfer_stream = torch.cuda.Stream(device=device) if self.enabled else None
        self.compute_stream = torch.cuda.default_stream(device=device) if self.enabled else None

    def disable_on_oom(self):
        self.enabled = False

    def prefetch_h2d(self, roi_frames_np):
        """Nạp bất đồng bộ mảng ROI lên GPU trên transfer_stream qua Pinned Host Memory."""
        if not self.enabled or not roi_frames_np:
            return None, None
        import torch

        orig_len = len(roi_frames_np)
        if orig_len == 1:
            roi_stack = np.stack([roi_frames_np[0], roi_frames_np[0]], axis=0)
        else:
            roi_stack = np.stack(roi_frames_np, axis=0)
        with torch.inference_mode():
            host_t = torch.from_numpy(roi_stack)
            if self.use_pinned:
                host_t = host_t.pin_memory()
            with torch.cuda.stream(self.transfer_stream):
                gpu_t = (
                    host_t.to(device=self.device, dtype=torch.float32, non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .unsqueeze(0)
                    .mul_(1.0 / 127.5)
                    .sub_(1.0)
                )
                ready_evt = torch.cuda.Event()
                ready_evt.record(self.transfer_stream)
            return gpu_t, ready_evt


def load_propainter_models(propainter_dir, device, use_half):
    """Nạp 3 mô hình ProPainter (RAFT_bi, RecurrentFlowCompleteNet, InpaintGenerator) đúng 1 lần."""
    propainter_path = Path(propainter_dir).resolve()
    if str(propainter_path) not in sys.path:
        sys.path.insert(0, str(propainter_path))

    from model.modules.flow_comp_raft import RAFT_bi
    from model.propainter import InpaintGenerator
    from model.recurrent_flow_completion import RecurrentFlowCompleteNet

    weights_dir = propainter_path / "weights"
    raft_ckpt = str(weights_dir / "raft-things.pth")
    flow_ckpt = str(weights_dir / "recurrent_flow_completion.pth")
    propainter_ckpt = str(weights_dir / "ProPainter.pth")

    fix_raft = RAFT_bi(raft_ckpt, device)
    if use_half and hasattr(fix_raft, "fix_raft") and hasattr(fix_raft.fix_raft, "args"):
        fix_raft.fix_raft.args.mixed_precision = True

    fix_flow_complete = RecurrentFlowCompleteNet(flow_ckpt)
    for p in fix_flow_complete.parameters():
        p.requires_grad = False
    fix_flow_complete.to(device)
    fix_flow_complete.eval()

    model = InpaintGenerator(model_path=propainter_ckpt).to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    if use_half:
        fix_flow_complete = fix_flow_complete.half()
        model = model.half()

    patch_propainter_for_speed(model)
    return fix_raft, fix_flow_complete, model


@_timed_on_main_thread("gpu")
def inpaint_roi_chunk(
    roi_frames_np,
    flow_mask_base,
    mask_dilated_base,
    fix_raft,
    fix_flow_complete,
    model,
    device,
    use_half,
    raft_iter=None,
    neighbor_length=None,
    neighbor_stride=None,
    ref_stride=None,
    progress_callback=None,
    per_frame_flow_masks=None,
    per_frame_masks_dilated=None,
    use_pinned_memory=False,
    cuda_ctx=None,
    prefetched_frames_gpu=None,
    prefetched_event=None,
    enc_dec_batch_pixels=2_000_000,
):
    """
    Chạy ProPainter Inpainting tối ưu trên một đoạn cảnh liên tục (continuous shot) các khung hình ROI:
    - Dùng torch.inference_mode(), Single-pass Shared RAFT (kèm Coarse-to-Fine 0.5x cho ROI lớn),
      PyTorch 2.6 SDPA + Cached FFN Normalizer, Pinned Host Memory & Double-Buffered CUDA Streams.
    - Hỗ trợ cả mặt nạ tĩnh (flow_mask_base) lẫn mặt nạ động theo từng khung hình (per_frame_flow_masks,
      per_frame_masks_dilated shape (1, T, 1, rh, rw)).
    """
    import torch
    import torch.nn.functional as F
    from einops import rearrange

    orig_len = len(roi_frames_np)
    if orig_len == 0:
        return np.empty((0, 0, 0, 3), dtype=np.float32)

    use_double_stream = bool(cuda_ctx is not None and cuda_ctx.enabled and device.type == "cuda")
    use_pin = bool(device.type == "cuda" and (use_pinned_memory or (cuda_ctx is not None and cuda_ctx.use_pinned)))

    if prefetched_frames_gpu is not None:
        _, video_length, _, rh, rw = prefetched_frames_gpu.size()
        roi_stack = None
    else:
        if orig_len == 1:
            roi_stack = np.stack([roi_frames_np[0], roi_frames_np[0]], axis=0)
        else:
            roi_stack = np.stack(roi_frames_np, axis=0)
        video_length, rh, rw, _ = roi_stack.shape

    max_side = max(rw, rh)
    roi_area = rw * rh
    small_roi = max_side <= 256
    large_roi = roi_area > 200_000

    eff_raft_iter = int(raft_iter) if (raft_iter and raft_iter > 0) else (6 if (small_roi or large_roi) else 10)
    if device.type == "cuda" and small_roi:
        eff_neighbor_length = int(neighbor_length) if (neighbor_length and neighbor_length > 0) else 16
        eff_neighbor_stride = int(neighbor_stride) if (neighbor_stride and neighbor_stride > 0) else 14
        eff_ref_stride = int(ref_stride) if (ref_stride and ref_stride > 0) else 25
    elif large_roi:
        eff_neighbor_length = int(neighbor_length) if (neighbor_length and neighbor_length > 0) else 8
        eff_neighbor_stride = int(neighbor_stride) if (neighbor_stride and neighbor_stride > 0) else 7
        eff_ref_stride = int(ref_stride) if (ref_stride and ref_stride > 0) else 16
    else:
        eff_neighbor_length = int(neighbor_length) if (neighbor_length and neighbor_length > 0) else 12
        eff_neighbor_stride = (
            int(neighbor_stride)
            if (neighbor_stride and neighbor_stride > 0)
            else max(2, (eff_neighbor_length * 2) // 3)
        )
        eff_ref_stride = int(ref_stride) if (ref_stride and ref_stride > 0) else 20

    model_dtype = torch.float16 if use_half else torch.float32
    batch_px = max(500_000, int(enc_dec_batch_pixels or 2_000_000))

    stream_cm = (
        torch.cuda.stream(cuda_ctx.compute_stream)
        if use_double_stream
        else contextlib.nullcontext()
    )

    with torch.inference_mode():
        if use_double_stream and prefetched_frames_gpu is not None and prefetched_event is not None:
            cuda_ctx.compute_stream.wait_event(prefetched_event)
            prefetched_frames_gpu.record_stream(cuda_ctx.compute_stream)

        with stream_cm:
            if prefetched_frames_gpu is not None:
                frames_fp32 = prefetched_frames_gpu
            else:
                host_t = torch.from_numpy(roi_stack)
                if use_pin:
                    host_t = host_t.pin_memory()
                frames_fp32 = (
                    host_t.to(device=device, dtype=torch.float32, non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .unsqueeze(0)
                    .mul_(1.0 / 127.5)
                    .sub_(1.0)
                )

            # Tối ưu 2 + Pha 3: Shared RAFT fnet/cnet 1 lượt (tự động Coarse-to-Fine 0.5x khi ROI lớn)
            gt_flows_bi = compute_bidirectional_raft_fast(
                fix_raft,
                frames_fp32,
                iters=eff_raft_iter,
                use_half=use_half,
                enc_dec_batch_pixels=batch_px,
            )

            if progress_callback:
                progress_callback(0.25)

            frames = frames_fp32.to(dtype=model_dtype)
            del frames_fp32
            if use_half:
                gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())

            if per_frame_flow_masks is not None:
                fm = per_frame_flow_masks
                if orig_len == 1 and fm.shape[1] == 1:
                    fm = fm.repeat(1, 2, 1, 1, 1)
                if use_pin and fm.device.type == "cpu":
                    fm = fm.pin_memory()
                flow_masks = fm.to(device=device, dtype=model_dtype, non_blocking=True).contiguous()
            else:
                flow_masks = flow_mask_base.expand(1, video_length, 1, rh, rw).contiguous()

            if per_frame_masks_dilated is not None:
                md = per_frame_masks_dilated
                if orig_len == 1 and md.shape[1] == 1:
                    md = md.repeat(1, 2, 1, 1, 1)
                if use_pin and md.device.type == "cpu":
                    md = md.pin_memory()
                masks_dilated = md.to(device=device, dtype=model_dtype, non_blocking=True).contiguous()
            else:
                masks_dilated = mask_dilated_base.expand(1, video_length, 1, rh, rw).contiguous()

            # Hoàn thiện luồng quang học (Recurrent Flow Completion)
            pred_flows_bi, _ = fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks)
            pred_flows_bi = fix_flow_complete.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks)
            del gt_flows_bi

            if progress_callback:
                progress_callback(0.45)

            # Lan truyền hình ảnh (Image Propagation)
            masked_frames = frames * (1.0 - masks_dilated)
            prop_imgs, updated_local_masks = model.img_propagation(
                masked_frames, pred_flows_bi, masks_dilated, "nearest"
            )
            updated_frames = (
                frames * (1.0 - masks_dilated)
                + prop_imgs.view(1, video_length, 3, rh, rw) * masks_dilated
            )
            updated_masks = updated_local_masks.view(1, video_length, 1, rh, rw)
            del masked_frames, prop_imgs, updated_local_masks, frames

            if progress_callback:
                progress_callback(0.60)

            # Trích xuất đặc trưng Encoder theo batch an toàn VRAM cho toàn bộ T khung hình của đoạn
            enc_in = torch.cat(
                [
                    updated_frames.view(video_length, 3, rh, rw),
                    masks_dilated.view(video_length, 1, rh, rw),
                    updated_masks.view(video_length, 1, rh, rw),
                ],
                dim=1,
            )
            enc_bs = max(4, int(batch_px // max(1, rh * rw)))
            if video_length <= enc_bs:
                all_enc = model.encoder(enc_in)
            else:
                all_enc = torch.cat(
                    [model.encoder(enc_in[i : i + enc_bs]) for i in range(0, video_length, enc_bs)],
                    dim=0,
                )
            del enc_in
            _, c, h, w = all_enc.size()
            all_enc = all_enc.view(1, video_length, c, h, w)
            fold_feat_size = (h, w)

            all_ds_flows_f = (
                F.interpolate(
                    pred_flows_bi[0].view(-1, 2, rh, rw),
                    scale_factor=1 / 4,
                    mode="bilinear",
                    align_corners=False,
                )
                / 4.0
            ).view(1, video_length - 1, 2, h, w)
            all_ds_flows_b = (
                F.interpolate(
                    pred_flows_bi[1].view(-1, 2, rh, rw),
                    scale_factor=1 / 4,
                    mode="bilinear",
                    align_corners=False,
                )
                / 4.0
            ).view(1, video_length - 1, 2, h, w)
            all_ds_mask_in = F.interpolate(
                masks_dilated.view(-1, 1, rh, rw), scale_factor=1 / 4, mode="nearest"
            ).view(1, video_length, 1, h, w)
            all_ds_mask_up = F.interpolate(
                updated_masks.view(-1, 1, rh, rw), scale_factor=1 / 4, mode="nearest"
            ).view(1, video_length, 1, h, w)

            all_mask_pool = model.max_pool(all_ds_mask_in.view(-1, 1, h, w))
            all_mask_pool = rearrange(
                all_mask_pool.view(
                    1, video_length, 1, all_mask_pool.size(-2), all_mask_pool.size(-1)
                ),
                "b t c h w -> b t h w c",
            ).contiguous()
            all_prop_mask = torch.cat([all_ds_mask_in, all_ds_mask_up], dim=2)

            comp_feat = torch.zeros((video_length, c, h, w), device=device, dtype=torch.float32)
            comp_weight = torch.zeros((video_length, 1, 1, 1), device=device, dtype=torch.float32)

            neighbor_half = max(2, eff_neighbor_length // 2)
            ref_num = 2 if video_length > 24 else -1
            feature_ranges = list(range(0, video_length, eff_neighbor_stride))
            if feature_ranges and (feature_ranges[-1] + neighbor_half < video_length - 1):
                feature_ranges.append(video_length - 1)
            total_feature_steps = max(1, len(feature_ranges))

            for step_idx, f in enumerate(feature_ranges, start=1):
                neighbor_ids = list(
                    range(max(0, f - neighbor_half), min(video_length, f + neighbor_half + 1))
                )
                if len(neighbor_ids) < 2:
                    neighbor_ids = list(range(max(0, video_length - 2), video_length))
                ref_ids = get_ref_index(f, neighbor_ids, video_length, eff_ref_stride, ref_num=ref_num)
                l_t = len(neighbor_ids)
                t_sel = l_t + len(ref_ids)

                local_feat = all_enc[:, neighbor_ids]
                ref_feat = all_enc[:, ref_ids]
                _, _, local_feat, _ = model.feat_prop_module(
                    local_feat,
                    all_ds_flows_f[:, neighbor_ids[:-1]],
                    all_ds_flows_b[:, neighbor_ids[:-1]],
                    all_prop_mask[:, neighbor_ids],
                    "bilinear",
                )
                enc_feat = torch.cat((local_feat, ref_feat), dim=1)
                trans_feat = model.ss(enc_feat.view(-1, c, h, w), 1, fold_feat_size)
                trans_feat = model.transformers(
                    trans_feat, fold_feat_size, all_mask_pool[:, neighbor_ids], t_dilation=2
                )
                trans_feat = model.sc(trans_feat, t_sel, fold_feat_size).view(1, t_sel, -1, h, w)
                refined = (enc_feat[0, :l_t] + trans_feat[0, :l_t]).float()

                comp_feat[neighbor_ids] += refined
                comp_weight[neighbor_ids] += 1.0

                if progress_callback and (step_idx == total_feature_steps or step_idx % 3 == 0):
                    progress_callback(0.60 + 0.35 * (step_idx / total_feature_steps))

            comp_feat = (comp_feat / comp_weight.clamp(min=1.0)).to(all_enc.dtype)
            dec_bs = max(4, int(batch_px // max(1, rh * rw)))
            if video_length <= dec_bs:
                pred_img = torch.tanh(model.decoder(comp_feat)).view(video_length, 3, rh, rw)
            else:
                pred_img = torch.cat(
                    [torch.tanh(model.decoder(comp_feat[i : i + dec_bs])) for i in range(0, video_length, dec_bs)],
                    dim=0,
                ).view(video_length, 3, rh, rw)
            gpu_out = (
                ((pred_img.float() + 1.0) * 127.5)
                .clamp(0.0, 255.0)
                .permute(0, 2, 3, 1)
                .contiguous()
            )
            if use_double_stream:
                done_evt = torch.cuda.Event()
                done_evt.record(cuda_ctx.compute_stream)

        # Kéo kết quả D2H qua Pinned Memory trên transfer_stream (nếu bật double-stream)
        if use_double_stream:
            gpu_out.record_stream(cuda_ctx.transfer_stream)
            with torch.cuda.stream(cuda_ctx.transfer_stream):
                cuda_ctx.transfer_stream.wait_event(done_evt)
                host_out = torch.empty(gpu_out.shape, dtype=torch.float32, pin_memory=use_pin)
                host_out.copy_(gpu_out, non_blocking=True)
            cuda_ctx.transfer_stream.synchronize()
            comp_frames = host_out.numpy()
        elif use_pin:
            host_out = torch.empty(gpu_out.shape, dtype=torch.float32, pin_memory=True)
            host_out.copy_(gpu_out, non_blocking=False)
            comp_frames = host_out.numpy()
        else:
            comp_frames = gpu_out.cpu().numpy()

        if progress_callback:
            progress_callback(1.0)

    return comp_frames[:orig_len]


def composite_roi_into_frame(full_frame, inpainted_roi_float, roi_box, blend_alpha):
    """Ghép mềm vùng ROI đã inpaint vào khung hình gốc (full_frame được cập nhật tại chỗ)."""
    rx, ry, rw, rh = roi_box
    orig_roi = full_frame[ry : ry + rh, rx : rx + rw].astype(np.float32)
    safe_roi = np.nan_to_num(
        np.asarray(inpainted_roi_float, dtype=np.float32),
        nan=orig_roi,
        posinf=255.0,
        neginf=0.0,
    )
    blended = orig_roi * (1.0 - blend_alpha) + safe_roi * blend_alpha
    full_frame[ry : ry + rh, rx : rx + rw] = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)
    return full_frame


class StreamingVideoWriter:
    """
    Tối ưu 4 (Multi-Backend Hardware Encoder + Parallel CPU Compositing + Async Queue Thread):
    - Tự chọn chuỗi bộ mã hóa phần cứng theo HardwareProfile: h264_nvenc → h264_qsv → h264_amf → libx264
      (preset theo hạng máy), tự động fallback mượt không crash.
    - Ghép ROI (composite_roi_into_frame) song song trên ThreadPoolExecutor (tối đa min(4, cpu_workers))
      và đẩy kết quả ra pipe FFmpeg đúng thứ tự khung hình (FIFO) trên luồng ghi riêng.
    """

    def __init__(self, output_path, width, height, fps, queue_size=None, hw_profile=None):
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if fps > 0 else 30.0
        self.hw_profile = hw_profile
        self.process = None
        self.av_container = None
        self.av_stream = None
        self.encoder_label = "x264"

        if queue_size is None:
            queue_size = int(getattr(hw_profile, "writer_queue_depth", 32) or 32)
        self._queue = queue.Queue(maxsize=max(8, int(queue_size)))
        self._error = None
        self._closed = False
        # Tổng thời gian luồng chính bị chặn vì hàng đợi ghi đầy (nút thắt mã hóa / ghép ROI)
        self.put_wait_seconds = 0.0

        comp_workers = max(1, min(4, int(getattr(hw_profile, "cpu_workers", 4) or 4)))
        self._comp_pool = (
            ThreadPoolExecutor(max_workers=comp_workers, thread_name_prefix="lunamedia-comp")
            if comp_workers > 1
            else None
        )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._open_encoder()

        self._thread = threading.Thread(
            target=self._writer_loop, name="lunamedia-video-writer", daemon=True
        )
        self._thread.start()

    def _build_ffmpeg_cmd_for_codec(self, codec_flags):
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "-",
            "-an",
        ]
        cmd.extend(codec_flags)
        cmd.append(str(self.output_path))
        return cmd

    def _encoder_candidates(self):
        x264_preset = str(getattr(self.hw_profile, "x264_preset", "veryfast") or "veryfast")
        codec_presets = {
            "h264_nvenc": (
                ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-pix_fmt", "yuv420p"],
                "NVENC",
            ),
            "h264_qsv": (
                ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "20", "-pix_fmt", "nv12"],
                "QSV",
            ),
            "h264_amf": (
                ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "20", "-qp_p", "20", "-pix_fmt", "yuv420p"],
                "AMF",
            ),
            "libx264": (
                ["-c:v", "libx264", "-preset", x264_preset, "-crf", "18", "-pix_fmt", "yuv420p"],
                "x264",
            ),
        }

        candidates = []
        seen = set()

        # Ưu tiên kết quả select_ffmpeg_encoder(hw_profile) nếu có
        selected = _select_encoder_safe(self.hw_profile)
        if selected is not None and len(selected) == 3:
            sel_codec, sel_flags, sel_label = selected
            if sel_codec and sel_flags:
                flags_list = list(sel_flags)
                if "-c:v" not in flags_list and "-vcodec" not in flags_list:
                    flags_list = ["-c:v", str(sel_codec)] + flags_list
                candidates.append((str(sel_codec), flags_list, str(sel_label or sel_codec)))
                seen.add(str(sel_codec))

        pref = getattr(self.hw_profile, "preferred_encoder", None)
        if pref and pref in codec_presets and pref not in seen:
            fl, lbl = codec_presets[pref]
            candidates.append((pref, fl, lbl))
            seen.add(pref)

        if self.hw_profile is None and is_nvenc_available() and "h264_nvenc" not in seen:
            fl, lbl = codec_presets["h264_nvenc"]
            candidates.append(("h264_nvenc", fl, lbl))
            seen.add("h264_nvenc")

        if "libx264" not in seen:
            fl, lbl = codec_presets["libx264"]
            candidates.append(("libx264", fl, lbl))
            seen.add("libx264")

        return candidates

    def _open_encoder(self):
        candidates = self._encoder_candidates()
        tried_hw = None
        for codec_name, codec_flags, label in candidates:
            try:
                proc = subprocess.Popen(
                    self._build_ffmpeg_cmd_for_codec(codec_flags),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                if proc.poll() is None:
                    self.process = proc
                    self.encoder_label = label
                    if tried_hw and codec_name == "libx264":
                        report_warning(f"{tried_hw} không khả dụng khi khởi tạo, đã chuyển sang libx264")
                    return
            except OSError:
                pass
            if codec_name != "libx264":
                tried_hw = codec_name

        # Fallback cuối cùng: PyAV libx264 nội bộ
        self.process = None
        self.av_container = av.open(str(self.output_path), mode="w")
        self.av_stream = self.av_container.add_stream("libx264", rate=round(self.fps))
        self.av_stream.width = self.width
        self.av_stream.height = self.height
        self.av_stream.pix_fmt = "yuv420p"
        self.encoder_label = "PyAV-x264"

    def _write_raw(self, frame_rgb_uint8):
        if not frame_rgb_uint8.flags["C_CONTIGUOUS"]:
            frame_rgb_uint8 = np.ascontiguousarray(frame_rgb_uint8)
        if self.process is not None and self.process.stdin is not None:
            self.process.stdin.write(memoryview(frame_rgb_uint8))
        elif self.av_container is not None and self.av_stream is not None:
            av_frame = av.VideoFrame.from_ndarray(frame_rgb_uint8, format="rgb24")
            for packet in self.av_stream.encode(av_frame):
                self.av_container.mux(packet)

    @staticmethod
    def _do_single_composite(full_frame, roi_float, roi_box, blend_alpha):
        return composite_roi_into_frame(full_frame, roi_float, roi_box, blend_alpha)

    @staticmethod
    def _do_multi_composite(full_frame, composites):
        for roi_float, roi_box, blend_alpha in composites:
            composite_roi_into_frame(full_frame, roi_float, roi_box, blend_alpha)
        return full_frame

    def _writer_loop(self):
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                kind = item[0]
                if kind == "raw":
                    self._write_raw(item[1])
                elif kind == "future":
                    self._write_raw(item[1].result())
                elif kind == "composite":
                    _, full_frame, roi_float, roi_box, blend_alpha = item
                    composite_roi_into_frame(full_frame, roi_float, roi_box, blend_alpha)
                    self._write_raw(full_frame)
                elif kind == "multi_composite":
                    _, full_frame, composites = item
                    for roi_float, roi_box, blend_alpha in composites:
                        composite_roi_into_frame(full_frame, roi_float, roi_box, blend_alpha)
                    self._write_raw(full_frame)
        except Exception as exc:
            self._error = exc
            # Rút hết hàng đợi để luồng chính không bị kẹt ở put()
            while True:
                try:
                    if self._queue.get_nowait() is None:
                        break
                except queue.Empty:
                    break

    def _timed_put(self, item):
        t0 = time.perf_counter()
        self._queue.put(item)
        self.put_wait_seconds += time.perf_counter() - t0

    def write_frame(self, frame_rgb_uint8):
        if self._error is not None:
            raise RuntimeError(f"Lỗi luồng ghi video: {self._error}") from self._error
        self._timed_put(("raw", frame_rgb_uint8))

    def write_composite_frame(self, full_frame, inpainted_roi_float, roi_box, blend_alpha):
        if self._error is not None:
            raise RuntimeError(f"Lỗi luồng ghi video: {self._error}") from self._error
        if self._comp_pool is not None:
            fut = self._comp_pool.submit(
                self._do_single_composite, full_frame, inpainted_roi_float, roi_box, blend_alpha
            )
            self._timed_put(("future", fut))
        else:
            self._timed_put(("composite", full_frame, inpainted_roi_float, roi_box, blend_alpha))

    def write_multi_composite_frame(self, full_frame, composites):
        if self._error is not None:
            raise RuntimeError(f"Lỗi luồng ghi video: {self._error}") from self._error
        if self._comp_pool is not None:
            fut = self._comp_pool.submit(self._do_multi_composite, full_frame, composites)
            self._timed_put(("future", fut))
        else:
            self._timed_put(("multi_composite", full_frame, composites))

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put(None)
            self._thread.join()
        finally:
            if self._comp_pool is not None:
                self._comp_pool.shutdown(wait=True, cancel_futures=True)
                self._comp_pool = None
            ffmpeg_err = None
            if self.process is not None:
                stderr_text = ""
                try:
                    if self.process.stdin is not None:
                        try:
                            self.process.stdin.close()
                        except OSError:
                            pass
                    if self.process.stderr is not None:
                        stderr_bytes = self.process.stderr.read()
                        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                    ret = self.process.wait()
                    if ret != 0:
                        ffmpeg_err = RuntimeError(
                            f"FFmpeg ({self.encoder_label}) mã hóa video thất bại (mã {ret}): {stderr_text}"
                        )
                finally:
                    self.process = None
            elif self.av_container is not None and self.av_stream is not None:
                try:
                    for packet in self.av_stream.encode():
                        self.av_container.mux(packet)
                finally:
                    self.av_container.close()
                    self.av_container = None
                    self.av_stream = None

            if self._error is not None:
                raise RuntimeError(f"Lỗi luồng ghi video: {self._error}") from self._error
            if ffmpeg_err is not None:
                raise ffmpeg_err


def _log_silhouette_and_alpha_info(mask_bundle, prefix_tag=""):
    sil_info = mask_bundle["silhouette_info"]
    rx, ry, rw, rh = mask_bundle["roi_box"]
    tag = f" {prefix_tag}" if prefix_tag else ""
    if sil_info["silhouette_used"]:
        cov = sil_info["coverage_pct"]
        keep = max(0.0, 100.0 - cov)
        print(
            f"[ProPainter 3.0]{tag} Auto-Silhouette: tách viền logo chiếm {cov:.1f}% ô chọn "
            f"(bảo toàn {keep:.1f}% nền gốc), ROI ôm sát {rw}x{rh}px.",
            flush=True,
        )
    else:
        print(
            f"[ProPainter 3.0]{tag} Auto-Silhouette: dùng toàn bộ vùng chọn (fallback an toàn), "
            f"ROI {rw}x{rh}px.",
            flush=True,
        )

    a_stats = sil_info["alpha_stats"]
    if a_stats["active"]:
        print(
            f"[ProPainter 3.0]{tag} Inverse Alpha Pre-Clean: kích hoạt (alpha_max={a_stats['alpha_max']:.2f}, "
            f"MAE nền giảm {a_stats['raw_mae']:.1f} -> {a_stats['pre_mae']:.1f}).",
            flush=True,
        )
    else:
        print(
            f"[ProPainter 3.0]{tag} Inverse Alpha Pre-Clean: logo đặc hoặc độ mờ thấp, giữ nguyên pixel đầu vào.",
            flush=True,
        )


def _log_dynamic_track_summary(tr_res, local_tmpl, segments=None):
    idx_lbl = f"Vùng #{tr_res.box_index + 1}"
    total = len(tr_res.tracks)
    hidden = max(0, total - tr_res.present_frames)
    seg_part = ""
    if segments is not None:
        n_static = sum(1 for s in segments if s.kind == "static")
        n_moving = sum(1 for s in segments if s.kind == "moving")
        n_skip = sum(1 for s in segments if s.kind == "skip")
        seg_part = f" | phân đoạn: {n_static} tĩnh, {n_moving} trôi, {n_skip} ẩn"
    print(
        f"[Dynamic Tracker] {idx_lbl}: hiện diện {tr_res.present_frames}/{total} khung hình "
        f"(nhảy góc: {tr_res.jump_count}, trôi: {tr_res.moving_frames} khung, ẩn bỏ qua: {hidden} khung{seg_part}).",
        flush=True,
    )
    sil_info = local_tmpl["silhouette_info"]
    a_stats = sil_info["alpha_stats"]
    sil_txt = (
        f"viền logo {sil_info['coverage_pct']:.1f}%"
        if sil_info["silhouette_used"]
        else "hộp đầy đủ (fallback)"
    )
    alpha_txt = (
        f"khử Alpha bật (alpha_max={a_stats['alpha_max']:.2f})"
        if a_stats["active"]
        else "khử Alpha tắt"
    )
    print(f"[Dynamic Tracker] {idx_lbl} (aligned {len(tr_res.aligned_samples)} mẫu): {sil_txt}, {alpha_txt}.", flush=True)


def _build_local_template_from_track(tr_res, mask_dilation=4, auto_silhouette=True):
    _, _, bw, bh = tr_res.ref_box
    rpad = tr_res.ring_pad
    if auto_silhouette and tr_res.aligned_samples is not None and len(tr_res.aligned_samples) >= 6:
        box_sil = extract_auto_silhouette_and_alpha_from_stack(
            tr_res.aligned_samples,
            (rpad, rpad, rpad + bw, rpad + bh),
            bw,
            bh,
        )
    else:
        full_box_sil = np.ones((bh, bw), dtype=np.uint8)
        box_sil = {
            "sil_box": full_box_sil,
            "silhouette_used": False,
            "coverage_pct": 100.0,
            "tight_rel_box": (0, 0, bw, bh),
            "alpha_box": None,
            "color_box": None,
            "alpha_W_box": None,
            "inv_denom_box": None,
            "residual_box": full_box_sil.copy(),
            "alpha_stats": {"active": False, "raw_mae": 0.0, "pre_mae": 0.0, "alpha_max": 0.0},
        }
    return build_box_local_templates(box_sil, mask_dilation=mask_dilation)


def _run_fast_dynamic_removal(
    video_path,
    output_video_path,
    target_boxes,
    width,
    height,
    fps,
    total_frames,
    ref_time=1.0,
    mask_dilation=4,
    auto_silhouette=True,
    frame_ranges=None,
    hw_profile=None,
    track_json=None,
):
    """Chế độ Siêu Tốc 3.0 (--mode fast --tracking dynamic): theo dõi 1 lượt + TELEA song song + HW Encode."""
    report_progress(2, "Siêu Tốc 3.0: Đang nạp hoặc dò quỹ đạo watermark trên toàn video...")

    def on_track_progress(frac, f_idx, est_tot):
        pct = 2 + int(10 * frac)
        report_progress(
            pct,
            f"Siêu Tốc 3.0: Đang dò vị trí watermark động ({f_idx}/{est_tot} khung hình)...",
        )

    pref_dec = getattr(hw_profile, "preferred_decoder", "pyav_auto") if hw_profile else "pyav_auto"
    pref_buf = getattr(hw_profile, "prefetch_frames", None) if hw_profile else None
    track_time_ranges = (
        [(r["start_f"], r["end_f"]) for r in frame_ranges] if frame_ranges is not None else None
    )
    track_results = None
    if track_json and Path(track_json).is_file():
        try:
            _, cached_tracks = load_track_cache(track_json)
            if cached_tracks:
                track_results = cached_tracks
                report_progress(12, "Siêu Tốc 3.0: Đã nạp sẵn tọa độ watermark theo thời gian (bỏ qua bước dò lại)...")
        except Exception as exc:
            report_warning(f"Không nạp được track cache ({exc}); chuyển sang dò trực tiếp.")

    if track_results is None:
        track_results = track_watermarks_across_video(
            video_path=video_path,
            ref_time_sec=ref_time,
            boxes=target_boxes,
            device=None,
            progress_cb=on_track_progress,
            time_ranges=track_time_ranges,
            preferred_decoder=pref_dec,
            prefetch_frames=pref_buf,
        )

    local_templates = []
    total_present = 0
    total_jumps = 0
    for tr_res in track_results:
        tmpl = _build_local_template_from_track(
            tr_res, mask_dilation=mask_dilation, auto_silhouette=auto_silhouette
        )
        local_templates.append(tmpl)
        total_present = max(total_present, tr_res.present_frames)
        total_jumps += tr_res.jump_count
        _log_dynamic_track_summary(tr_res, tmpl)

    if total_present == 0:
        import shutil

        report_warning("Không phát hiện watermark nào khớp với mẫu đã chọn; sao chép nguyên video gốc không cần mã hóa lại.")
        shutil.copy2(video_path, output_video_path)
        report_progress(96, "Siêu Tốc 3.0: Đã bỏ qua toàn bộ khung sạch; đang đóng gói đầu ra...")
        return output_video_path

    writer = StreamingVideoWriter(output_video_path, width, height, fps, hw_profile=hw_profile)
    enc_label = writer.encoder_label
    print(f"[ProPainter 3.0] Bộ mã hóa đầu ra: {enc_label}", flush=True)

    n_boxes = len(track_results)
    box_tag = f"{n_boxes} vùng động" if n_boxes > 1 else "động"
    jump_tag = f" · {total_jumps} lần nhảy" if total_jumps > 0 else ""
    tier_tag = f"Hạng {hw_profile.tier} · " if hw_profile is not None else ""
    stage_base = f"Siêu Tốc 3.0 ({tier_tag}{box_tag}{jump_tag} · {enc_label}"
    report_progress(13, f"{stage_base}): Đang bắt đầu xóa watermark theo quỹ đạo...")

    def _process_one_dynamic_fast_frame(item):
        f_idx, full_rgb = item
        for k in range(n_boxes):
            tracks_k = track_results[k].tracks
            if f_idx >= len(tracks_k):
                continue
            tr = tracks_k[f_idx]
            if not tr.present:
                continue
            tmpl = local_templates[k]
            mpad = tmpl["mpad"]
            work_pad = max(24, mpad + 4)

            px0 = max(0, tr.x - work_pad)
            py0 = max(0, tr.y - work_pad)
            px1 = min(width, tr.x + tr.w + work_pad)
            py1 = min(height, tr.y + tr.h + work_pad)
            pw = px1 - px0
            ph = py1 - py0
            if pw <= 0 or ph <= 0:
                continue

            roi_orig = full_rgb[py0:py1, px0:px1]
            roi_work = _apply_local_inverse_alpha(roi_orig, tmpl, tr.x - px0, tr.y - py0)
            if tmpl["has_residual"]:
                res_mask = np.zeros((ph, pw), dtype=np.uint8)
                _stamp_array(res_mask, tmpl["local_residual_u8"], tr.x - px0, tr.y - py0, mode="assign")
                roi_inpainted = cv2.inpaint(roi_work, res_mask, 3, cv2.INPAINT_TELEA)
            else:
                roi_inpainted = roi_work

            blend_alpha = np.zeros((ph, pw, 1), dtype=np.float32)
            _stamp_array(
                blend_alpha,
                tmpl["local_blend_alpha"],
                tr.x - px0 - mpad,
                tr.y - py0 - mpad,
                mode="max",
            )
            composite_roi_into_frame(
                full_rgb, roi_inpainted.astype(np.float32), (px0, py0, pw, ph), blend_alpha
            )
        return full_rgb

    processed_frames = 0
    skipped_clean_frames = 0
    est_tot = max(total_frames, len(track_results[0].tracks) if track_results else 0)
    report_step = max(24, est_tot // 45) if est_tot > 0 else 48
    batch_size = 16
    fast_workers = max(1, min(6, int(getattr(hw_profile, "cpu_workers", 4) or 4)))
    t_start = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=fast_workers) as pool:
            batch = []
            f_cursor = 0

            def _maybe_report():
                if processed_frames % report_step == 0:
                    elapsed = max(0.05, time.perf_counter() - t_start)
                    cur_fps = processed_frames / elapsed
                    if est_tot > 0:
                        pct = 13 + int(82 * min(processed_frames, est_tot) / est_tot)
                        report_progress(
                            pct,
                            f"{stage_base} · {cur_fps:.0f} fps): "
                            f"{min(processed_frames, est_tot)}/{est_tot} khung hình",
                        )
                    else:
                        report_progress(
                            55,
                            f"{stage_base} · {cur_fps:.0f} fps): {processed_frames} khung hình",
                        )

            def flush_batch():
                nonlocal processed_frames
                if not batch:
                    return
                for cleaned in pool.map(_process_one_dynamic_fast_frame, batch):
                    writer.write_frame(cleaned)
                    processed_frames += 1
                    _maybe_report()
                batch.clear()

            for rgb in iter_video_frames_rgb24(video_path, preferred_decoder=pref_dec):
                any_present = any(
                    f_cursor < len(track_results[k].tracks)
                    and track_results[k].tracks[f_cursor].present
                    for k in range(n_boxes)
                )
                if not any_present:
                    if batch:
                        flush_batch()
                    writer.write_frame(rgb)
                    processed_frames += 1
                    skipped_clean_frames += 1
                    _maybe_report()
                else:
                    batch.append((f_cursor, rgb))
                    if len(batch) >= batch_size:
                        flush_batch()
                f_cursor += 1
            flush_batch()
    finally:
        writer.close()

    if processed_frames <= 0:
        raise RuntimeError(f"Không xử lý được khung hình nào từ video: {video_path}")

    avg_fps = processed_frames / max(0.05, time.perf_counter() - t_start)
    skip_note = (
        f" (bỏ qua {skipped_clean_frames} khung sạch)"
        if skipped_clean_frames > 0
        else ""
    )
    report_progress(
        96,
        f"{stage_base} · {avg_fps:.0f} fps): Đã xử lý xong {processed_frames} khung hình{skip_note}; đang ghép âm thanh gốc...",
    )
    return output_video_path


def run_fast_contour_removal(
    video_path,
    output_video_path,
    box=None,
    boxes=None,
    time_ranges=None,
    mask_path=None,
    mask_dilation=4,
    auto_silhouette=True,
    tracking="static",
    ref_time=1.0,
    hw_profile=None,
    perf_profile="auto",
    track_json=None,
):
    """
    Chế độ Siêu Tốc 3.0 (--mode fast):
    - Hỗ trợ cả watermark tĩnh (1 hoặc nhiều vùng độc lập, kèm khoảng giây từng vùng) lẫn watermark động.
    - Auto-Silhouette Mask + Inverse Alpha Pre-Clean + ThreadPoolExecutor theo CPU Profile + HW Encode.
    """
    video_path = Path(video_path).resolve()
    output_video_path = Path(output_video_path).resolve()

    if hw_profile is None:
        hw_profile = get_hardware_profile(perf_profile=perf_profile)
        log_hardware_profile(hw_profile)

    tracking = (tracking or "static").strip().lower()
    total_frames, width, height, fps = probe_video(video_path)
    if width <= 0 or height <= 0:
        raise ValueError(f"Không xác định được kích thước khung hình của video: {video_path}")

    target_boxes, norm_time_ranges = _normalize_boxes_and_time_ranges(
        box, boxes, time_ranges, width, height
    )
    frame_ranges, has_any_limit = _resolve_frame_ranges(norm_time_ranges, total_frames, fps)
    if has_any_limit:
        _log_time_ranges(frame_ranges, total_frames)

    custom_mask_exists = bool(mask_path and Path(mask_path).is_file())
    has_track_cache = bool(track_json and Path(track_json).is_file())

    if (tracking == "dynamic" or has_track_cache) and target_boxes and not custom_mask_exists:
        return _run_fast_dynamic_removal(
            video_path=video_path,
            output_video_path=output_video_path,
            target_boxes=target_boxes,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            ref_time=ref_time,
            mask_dilation=mask_dilation,
            auto_silhouette=auto_silhouette,
            frame_ranges=frame_ranges if has_any_limit else None,
            hw_profile=hw_profile,
            track_json=track_json,
        )

    report_progress(2, "Siêu Tốc 3.0: Đang phân tích viền logo & bản đồ độ mờ Alpha...")

    if len(target_boxes) > 1 and not custom_mask_exists:
        mask_bundles = []
        for idx, b in enumerate(target_boxes):
            r_info = frame_ranges[idx]
            bundle = build_roi_masks(
                width=width,
                height=height,
                box=b,
                mask_path=None,
                mask_dilation=mask_dilation,
                video_path=video_path,
                auto_silhouette=auto_silhouette,
                num_samples=32,
                start_sec=r_info["start_sec"],
                end_sec=r_info["end_sec"],
            )
            _log_silhouette_and_alpha_info(bundle, prefix_tag=f"[Vùng #{idx + 1}]")
            mask_bundles.append(bundle)
    else:
        single_box = target_boxes[0] if target_boxes else box
        r0 = frame_ranges[0] if frame_ranges else {"start_sec": None, "end_sec": None}
        bundle = build_roi_masks(
            width=width,
            height=height,
            box=single_box,
            mask_path=mask_path,
            mask_dilation=mask_dilation,
            video_path=video_path,
            auto_silhouette=auto_silhouette,
            num_samples=32,
            start_sec=r0["start_sec"],
            end_sec=r0["end_sec"],
        )
        _log_silhouette_and_alpha_info(bundle)
        mask_bundles = [bundle]

    bundle_entries = []
    for bundle in mask_bundles:
        residual_u8 = bundle["roi_residual_u8"]
        bundle_entries.append(
            (
                bundle["roi_box"],
                bundle["blend_alpha"],
                bundle["alpha_params"],
                residual_u8,
                bool(np.any(residual_u8 > 0)),
            )
        )

    writer = StreamingVideoWriter(output_video_path, width, height, fps, hw_profile=hw_profile)
    enc_label = writer.encoder_label
    print(f"[ProPainter 3.0] Bộ mã hóa đầu ra: {enc_label}", flush=True)

    tier_tag = f"Hạng {hw_profile.tier} · " if hw_profile is not None else ""
    if len(mask_bundles) == 1:
        sil_info = mask_bundles[0]["silhouette_info"]
        cov_text = (
            f"viền logo {sil_info['coverage_pct']:.0f}%"
            if sil_info["silhouette_used"]
            else "vùng chọn"
        )
        alpha_text = " + khử Alpha" if sil_info["alpha_stats"]["active"] else ""
        tr_text = " · theo khoảng giây" if has_any_limit else ""
        stage_base = f"Siêu Tốc 3.0 ({tier_tag}{cov_text}{alpha_text}{tr_text} · {enc_label}"
    else:
        tr_text = " · theo khoảng giây" if has_any_limit else ""
        stage_base = f"Siêu Tốc 3.0 ({tier_tag}{len(mask_bundles)} vùng độc lập{tr_text} · {enc_label}"
    report_progress(8, f"{stage_base}): Đang bắt đầu xử lý khung hình...")

    def _process_fast_entries(full_rgb, indices):
        for idx in indices:
            roi_box, blend_alpha, alpha_params, residual_u8, has_residual = bundle_entries[idx]
            rx, ry, rw, rh = roi_box
            roi_orig = full_rgb[ry : ry + rh, rx : rx + rw]
            roi_work = apply_inverse_alpha_preclean(roi_orig, alpha_params)
            if has_residual:
                roi_inpainted = cv2.inpaint(roi_work, residual_u8, 3, cv2.INPAINT_TELEA)
            else:
                roi_inpainted = roi_work
            composite_roi_into_frame(
                full_rgb, roi_inpainted.astype(np.float32), roi_box, blend_alpha
            )
        return full_rgb

    all_bundle_indices = tuple(range(len(bundle_entries)))

    def _process_one_fast_frame(full_rgb):
        return _process_fast_entries(full_rgb, all_bundle_indices)

    def _process_one_timed_fast_frame(item):
        active_indices, full_rgb = item
        return _process_fast_entries(full_rgb, active_indices)

    processed_frames = 0
    skipped_clean_frames = 0
    report_step = max(24, total_frames // 45) if total_frames > 0 else 48
    batch_size = 16
    fast_workers = max(1, min(6, int(getattr(hw_profile, "cpu_workers", 4) or 4)))
    pref_dec = getattr(hw_profile, "preferred_decoder", "pyav_auto") if hw_profile else "pyav_auto"
    t_start = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=fast_workers) as pool:
            batch = []

            def _maybe_report_fast():
                if processed_frames % report_step == 0:
                    elapsed = max(0.05, time.perf_counter() - t_start)
                    cur_fps = processed_frames / elapsed
                    if total_frames > 0:
                        pct = 8 + int(87 * min(processed_frames, total_frames) / total_frames)
                        report_progress(
                            pct,
                            f"{stage_base} · {cur_fps:.0f} fps): "
                            f"{min(processed_frames, total_frames)}/{total_frames} khung hình",
                        )
                    else:
                        report_progress(
                            50,
                            f"{stage_base} · {cur_fps:.0f} fps): {processed_frames} khung hình",
                        )

            def flush_batch():
                nonlocal processed_frames
                if not batch:
                    return
                mapper = _process_one_timed_fast_frame if has_any_limit else _process_one_fast_frame
                for cleaned in pool.map(mapper, batch):
                    writer.write_frame(cleaned)
                    processed_frames += 1
                    _maybe_report_fast()
                batch.clear()

            f_cursor = 0
            for rgb in iter_video_frames_rgb24(video_path, preferred_decoder=pref_dec):
                if has_any_limit:
                    active_idx = tuple(
                        i
                        for i in range(len(bundle_entries))
                        if i < len(frame_ranges)
                        and frame_ranges[i]["start_f"] <= f_cursor
                        and (
                            frame_ranges[i]["end_f"] is None
                            or f_cursor <= frame_ranges[i]["end_f"]
                        )
                    )
                    if not active_idx:
                        if batch:
                            flush_batch()
                        writer.write_frame(rgb)
                        processed_frames += 1
                        skipped_clean_frames += 1
                        _maybe_report_fast()
                    else:
                        batch.append((active_idx, rgb))
                        if len(batch) >= batch_size:
                            flush_batch()
                else:
                    batch.append(rgb)
                    if len(batch) >= batch_size:
                        flush_batch()
                f_cursor += 1
            flush_batch()
    finally:
        writer.close()

    if processed_frames <= 0:
        raise RuntimeError(f"Không xử lý được khung hình nào từ video: {video_path}")

    avg_fps = processed_frames / max(0.05, time.perf_counter() - t_start)
    skip_note = (
        f" (bỏ qua {skipped_clean_frames} khung sạch)"
        if skipped_clean_frames > 0
        else ""
    )
    report_progress(
        96,
        f"{stage_base} · {avg_fps:.0f} fps): Đã xử lý xong {processed_frames} khung hình{skip_note}; đang ghép âm thanh gốc...",
    )
    return output_video_path


def _inpaint_with_oom_retry(
    roi_frames_np,
    flow_mask_base,
    mask_dilated_base,
    fix_raft,
    fix_flow_complete,
    model,
    device,
    use_half,
    raft_iter=None,
    neighbor_length=None,
    neighbor_stride=None,
    ref_stride=None,
    progress_callback=None,
    per_frame_flow_masks=None,
    per_frame_masks_dilated=None,
    use_pinned_memory=False,
    cuda_ctx=None,
    prefetched_frames_gpu=None,
    prefetched_event=None,
    enc_dec_batch_pixels=2_000_000,
):
    import torch

    try:
        return inpaint_roi_chunk(
            roi_frames_np=roi_frames_np,
            flow_mask_base=flow_mask_base,
            mask_dilated_base=mask_dilated_base,
            fix_raft=fix_raft,
            fix_flow_complete=fix_flow_complete,
            model=model,
            device=device,
            use_half=use_half,
            raft_iter=raft_iter,
            neighbor_length=neighbor_length,
            neighbor_stride=neighbor_stride,
            ref_stride=ref_stride,
            progress_callback=progress_callback,
            per_frame_flow_masks=per_frame_flow_masks,
            per_frame_masks_dilated=per_frame_masks_dilated,
            use_pinned_memory=use_pinned_memory,
            cuda_ctx=cuda_ctx,
            prefetched_frames_gpu=prefetched_frames_gpu,
            prefetched_event=prefetched_event,
            enc_dec_batch_pixels=enc_dec_batch_pixels,
        )
    except torch.cuda.OutOfMemoryError:
        if cuda_ctx is not None:
            cuda_ctx.disable_on_oom()
        prefetched_frames_gpu = None
        prefetched_event = None
        torch.cuda.empty_cache()
        reduced_batch_px = max(500_000, int(enc_dec_batch_pixels or 2_000_000) // 2)
        n = len(roi_frames_np)
        if n > 20:
            mid = n // 2
            pf_f1 = per_frame_flow_masks[:, :mid] if per_frame_flow_masks is not None else None
            pf_f2 = per_frame_flow_masks[:, mid:] if per_frame_flow_masks is not None else None
            pf_d1 = per_frame_masks_dilated[:, :mid] if per_frame_masks_dilated is not None else None
            pf_d2 = per_frame_masks_dilated[:, mid:] if per_frame_masks_dilated is not None else None
            p1 = inpaint_roi_chunk(
                roi_frames_np=roi_frames_np[:mid],
                flow_mask_base=flow_mask_base,
                mask_dilated_base=mask_dilated_base,
                fix_raft=fix_raft,
                fix_flow_complete=fix_flow_complete,
                model=model,
                device=device,
                use_half=use_half,
                raft_iter=raft_iter,
                neighbor_length=neighbor_length,
                neighbor_stride=neighbor_stride,
                ref_stride=ref_stride,
                progress_callback=None,
                per_frame_flow_masks=pf_f1,
                per_frame_masks_dilated=pf_d1,
                use_pinned_memory=use_pinned_memory,
                cuda_ctx=None,
                enc_dec_batch_pixels=reduced_batch_px,
            )
            torch.cuda.empty_cache()
            p2 = inpaint_roi_chunk(
                roi_frames_np=roi_frames_np[mid:],
                flow_mask_base=flow_mask_base,
                mask_dilated_base=mask_dilated_base,
                fix_raft=fix_raft,
                fix_flow_complete=fix_flow_complete,
                model=model,
                device=device,
                use_half=use_half,
                raft_iter=raft_iter,
                neighbor_length=neighbor_length,
                neighbor_stride=neighbor_stride,
                ref_stride=ref_stride,
                progress_callback=progress_callback,
                per_frame_flow_masks=pf_f2,
                per_frame_masks_dilated=pf_d2,
                use_pinned_memory=use_pinned_memory,
                cuda_ctx=None,
                enc_dec_batch_pixels=reduced_batch_px,
            )
            return np.concatenate([p1, p2], axis=0)

        return inpaint_roi_chunk(
            roi_frames_np=roi_frames_np,
            flow_mask_base=flow_mask_base,
            mask_dilated_base=mask_dilated_base,
            fix_raft=fix_raft,
            fix_flow_complete=fix_flow_complete,
            model=model,
            device=device,
            use_half=use_half,
            raft_iter=raft_iter,
            neighbor_length=neighbor_length,
            neighbor_stride=neighbor_stride,
            ref_stride=ref_stride,
            progress_callback=progress_callback,
            per_frame_flow_masks=per_frame_flow_masks,
            per_frame_masks_dilated=per_frame_masks_dilated,
            use_pinned_memory=use_pinned_memory,
            cuda_ctx=None,
            enc_dec_batch_pixels=reduced_batch_px,
        )


def _cap_chunk_size_for_vram(chunk_size, max_roi_area, has_cuda, hw_profile=None):
    """Giới hạn số khung hình mỗi đoạn theo HardwareProfile (VRAM budget + áp lực bộ nhớ thời gian thực)."""
    if hw_profile is not None:
        pixel_budget = int(getattr(hw_profile, "vram_pixel_budget", 10_000_000 if has_cuda else 5_000_000))
    else:
        pixel_budget = 10_000_000 if has_cuda else 5_000_000
    vram_max = max(16, int(pixel_budget // max(1, int(max_roi_area))))
    capped = max(16, min(int(chunk_size), vram_max))
    capped, _ = _check_mem_pressure_safe(hw_profile, capped)
    return max(16, int(capped))


def _configure_ai_device(use_fp16, hw_profile=None):
    import torch

    cuda_avail = torch.cuda.is_available()
    has_cuda = bool(cuda_avail and (hw_profile is None or getattr(hw_profile, "use_cuda", True)))
    device = torch.device("cuda" if has_cuda else "cpu")
    if has_cuda:
        # Tối ưu 1: Tắt cudnn.benchmark; bật TF32 theo SM >= 8.0 của HardwareProfile
        torch.backends.cudnn.benchmark = False
        allow_tf32 = bool(getattr(hw_profile, "use_tf32", True)) if hw_profile is not None else True
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        gpu_name = torch.cuda.get_device_name(0)
        short_gpu = gpu_name.replace("NVIDIA GeForce ", "").strip()
        device_label = f"GPU CUDA ({gpu_name})"
    else:
        report_warning("không có GPU CUDA, AI đang chạy bằng CPU nên sẽ chậm hơn GPU")
        short_gpu = "CPU"
        device_label = "CPU"

    if use_fp16 is None:
        # Bảo vệ GTX 10-series (sm <= 6.1): chỉ bật FP16 khi HardwareProfile cho phép (sm >= 7.0)
        use_half = bool(getattr(hw_profile, "use_fp16", has_cuda)) and has_cuda
    else:
        use_half = bool(use_fp16) and has_cuda
    return has_cuda, device, short_gpu, device_label, use_half


def _run_ai_multibox_static_inpainting(
    video_path,
    output_video_path,
    propainter_dir,
    target_boxes,
    width,
    height,
    fps,
    total_frames,
    chunk_size,
    overlap,
    mask_dilation,
    neighbor_length,
    neighbor_stride,
    ref_stride,
    raft_iter,
    use_fp16,
    auto_silhouette,
    hw_profile=None,
):
    """
    Chế độ AI 3.0 đa vùng tĩnh (--mode ai --tracking static với >= 2 --box):
    Mỗi vùng watermark giữ riêng ROI gọn, mặt nạ silhouette và bản đồ Alpha độc lập — tuyệt đối không
    gộp 2 vùng xa nhau thành 1 ROI khổng lồ.
    """
    import torch

    report_progress(1, f"AI 3.0: Đang phân tích viền logo & Alpha cho {len(target_boxes)} vùng độc lập...")
    has_cuda, device, short_gpu, device_label, use_half = _configure_ai_device(use_fp16, hw_profile)
    use_pinned = bool(getattr(hw_profile, "use_pinned_memory", False)) if hw_profile else False
    enc_dec_px = int(getattr(hw_profile, "enc_dec_batch_pixels", 2_000_000)) if hw_profile else 2_000_000
    cpu_workers = int(getattr(hw_profile, "cpu_workers", 4)) if hw_profile else 4
    pref_dec = getattr(hw_profile, "preferred_decoder", "pyav_auto") if hw_profile else "pyav_auto"
    cuda_ctx = _CudaDoubleStreamContext(
        device,
        use_pinned_memory=use_pinned,
        cuda_streams=getattr(hw_profile, "cuda_streams", 1) if hw_profile else 1,
    )

    # Nạp mô hình ProPainter trên luồng phụ trong lúc CPU phân tích viền logo/Alpha các vùng song song
    model_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lunamedia-model-load")
    try:
        model_future = model_pool.submit(load_propainter_models, propainter_dir, device, use_half)
        mask_bundles = _build_roi_masks_parallel(
            [
                dict(
                    width=width,
                    height=height,
                    box=b,
                    mask_path=None,
                    mask_dilation=mask_dilation,
                    video_path=video_path,
                    auto_silhouette=auto_silhouette,
                    num_samples=44,
                )
                for b in target_boxes
            ]
        )
        for idx, bundle in enumerate(mask_bundles):
            _log_silhouette_and_alpha_info(bundle, prefix_tag=f"[Vùng #{idx + 1}]")
    except BaseException:
        model_pool.shutdown(wait=True, cancel_futures=True)
        raise

    n_boxes = len(mask_bundles)
    max_roi_area = max(b["roi_box"][2] * b["roi_box"][3] for b in mask_bundles)

    if chunk_size is None or chunk_size <= 0:
        chunk_size = (
            int(getattr(hw_profile, "default_chunk_size", 100 if has_cuda else 50))
            if hw_profile
            else (100 if has_cuda else 50)
        )
    else:
        chunk_size = max(24, int(chunk_size))
    chunk_size = _cap_chunk_size_for_vram(chunk_size, max_roi_area, has_cuda, hw_profile)

    if overlap is None or overlap < 0:
        overlap = 8 if has_cuda else 6
    overlap = min(int(overlap), max(2, chunk_size // 4))
    step = chunk_size - overlap

    free_ram = available_physical_memory()
    chunk_ram_needed = chunk_size * (width * height * 3 + max_roi_area * 32 * n_boxes)
    if free_ram and chunk_ram_needed > free_ram:
        chunk_size = max(20, int(free_ram // max(1, (width * height * 3 + max_roi_area * 32 * n_boxes) * 2)))
        overlap = min(overlap, max(2, chunk_size // 4))
        step = chunk_size - overlap

    estimated_chunks = (
        1
        if total_frames <= chunk_size
        else 1 + max(1, (total_frames - chunk_size + step - 1) // step)
    )

    report_progress(
        4,
        f"Đang nạp mô hình AI ProPainter 3.0 ({device_label}{', FP16' if use_half else ''})...",
    )
    try:
        fix_raft, fix_flow_complete, model = model_future.result()
    finally:
        model_pool.shutdown(wait=True)

    model_dtype = torch.float16 if use_half else torch.float32
    gpu_masks = []
    for bundle in mask_bundles:
        _, _, rw, rh = bundle["roi_box"]
        fm_base = (
            torch.from_numpy(bundle["flow_mask_np"])
            .to(device=device, dtype=model_dtype)
            .view(1, 1, 1, rh, rw)
        )
        md_base = (
            torch.from_numpy(bundle["mask_dilated_np"])
            .to(device=device, dtype=model_dtype)
            .view(1, 1, 1, rh, rw)
        )
        gpu_masks.append((fm_base, md_base))

    writer = StreamingVideoWriter(output_video_path, width, height, fps, hw_profile=hw_profile)
    enc_label = writer.encoder_label
    tier_tag = f"Hạng {hw_profile.tier} · " if hw_profile is not None else ""
    roi_summary = ", ".join(f"{b['roi_box'][2]}x{b['roi_box'][3]}" for b in mask_bundles)
    print(f"[ProPainter 3.0] Bộ mã hóa đầu ra: {enc_label} | {n_boxes} ROI độc lập: {roi_summary}", flush=True)
    report_progress(
        8,
        f"Đã nạp AI 3.0 ({tier_tag}{short_gpu} · {enc_label}) — {n_boxes} vùng độc lập ({roi_summary})",
    )

    # Giải mã trước theo HardwareProfile; luồng đọc hỗ trợ NVDEC + dò chuyển cảnh + cắt ROI đa luồng
    chunk_queue = queue.Queue(maxsize=_chunk_queue_depth(chunk_size, width, height, hw_profile=hw_profile))
    reader_stop = threading.Event()
    reader_error = [None]
    tail_merge_threshold = overlap + 10

    def _chunk_reader_worker():
        try:
            frame_iter = iter_video_frames_rgb24(
                video_path, preferred_decoder=pref_dec, stop_event=reader_stop
            )
            lookahead = []
            stream_exhausted = False

            def pull_frames(count):
                nonlocal stream_exhausted
                pulled = []
                while len(pulled) < count and lookahead:
                    pulled.append(lookahead.pop(0))
                while len(pulled) < count and not stream_exhausted:
                    try:
                        pulled.append(next(frame_iter))
                    except StopIteration:
                        stream_exhausted = True
                        break
                return pulled

            def peek_has_more_than(threshold):
                nonlocal stream_exhausted
                while len(lookahead) <= threshold and not stream_exhausted:
                    try:
                        lookahead.append(next(frame_iter))
                    except StopIteration:
                        stream_exhausted = True
                        break
                return len(lookahead) > threshold

            carry_frames = []
            while not reader_stop.is_set():
                cur_frames = list(carry_frames)
                needed = chunk_size - len(cur_frames)
                if needed > 0:
                    cur_frames.extend(pull_frames(needed))
                if not cur_frames:
                    break
                has_more = peek_has_more_than(tail_merge_threshold)
                if not has_more and lookahead:
                    cur_frames.extend(lookahead)
                    lookahead.clear()
                carry_frames = (
                    cur_frames[max(0, len(cur_frames) - overlap) :] if has_more else []
                )
                pre_cuts = detect_scene_cuts(cur_frames)
                pre_crops = [
                    _prepare_roi_crops(
                        cur_frames, bundle["roi_box"], bundle["alpha_params"], max_workers=cpu_workers
                    )
                    for bundle in mask_bundles
                ]
                while not reader_stop.is_set():
                    try:
                        chunk_queue.put((cur_frames, has_more, pre_cuts, pre_crops), timeout=0.25)
                        break
                    except queue.Full:
                        continue
                if not has_more:
                    break
        except Exception as exc:
            reader_error[0] = exc
        finally:
            while True:
                try:
                    chunk_queue.put(None, timeout=0.25)
                    break
                except queue.Full:
                    if reader_stop.is_set():
                        break

    reader_thread = threading.Thread(
        target=_chunk_reader_worker, name="lunamedia-multibox-reader", daemon=True
    )
    reader_thread.start()

    processed_frames = 0
    chunk_index = 0
    total_scene_cuts = 0
    prev_overlap_list = None
    t_infer_start = time.perf_counter()
    _PERF.reset()
    read_wait = 0.0

    try:
        while True:
            t_wait = time.perf_counter()
            item = chunk_queue.get()
            read_wait += time.perf_counter() - t_wait
            if item is None:
                if reader_error[0] is not None:
                    raise reader_error[0]
                break

            chunk_full_frames, has_more_chunks, scene_cuts, crops_per_box = item
            chunk_index += 1
            cur_len = len(chunk_full_frames)
            display_total_chunks = (
                max(chunk_index, estimated_chunks) if has_more_chunks else chunk_index
            )

            if scene_cuts:
                prev_ov_len = len(prev_overlap_list[0]) if prev_overlap_list else 0
                new_cuts = [c for c in scene_cuts if (prev_overlap_list is None or c >= prev_ov_len)]
                total_scene_cuts += len(new_cuts)

            shot_bounds = [0] + scene_cuts + [cur_len]
            chunk_commit_len = cur_len - overlap if has_more_chunks else cur_len
            end_frame_num = processed_frames + chunk_commit_len
            total_label = total_frames if total_frames > 0 else end_frame_num

            def on_chunk_subprogress(fraction):
                est_done = processed_frames + int(round(chunk_commit_len * fraction))
                if total_frames > 0:
                    est_done = min(total_frames, est_done)
                    pct = 8 + int(87 * est_done / max(1, total_frames))
                else:
                    pct = min(94, 8 + chunk_index * 5)
                elapsed = max(0.1, time.perf_counter() - t_infer_start)
                live_fps = est_done / elapsed
                fps_tag = f" · {live_fps:.0f} fps" if est_done >= 20 else ""
                report_progress(
                    pct,
                    f"Đang xử lý AI 3.0 ({tier_tag}{n_boxes} vùng · {short_gpu} · {enc_label}{fps_tag}): "
                    f"Đoạn {chunk_index}/{display_total_chunks} — "
                    f"{min(end_frame_num, total_label)}/{total_label} khung hình",
                )

            on_chunk_subprogress(0.03)

            inpainted_per_box = []
            for b_idx, bundle in enumerate(mask_bundles):
                fm_base, md_base = gpu_masks[b_idx]
                roi_crops = crops_per_box[b_idx]
                crops_per_box[b_idx] = None

                shots = [
                    (shot_bounds[si], shot_bounds[si + 1])
                    for si in range(len(shot_bounds) - 1)
                    if shot_bounds[si + 1] > shot_bounds[si]
                ]
                parts = []
                pref_gpu, pref_evt = (None, None)
                for si, (s_start, s_end) in enumerate(shots):
                    sub_rois = roi_crops[s_start:s_end]
                    cur_gpu, cur_evt = pref_gpu, pref_evt
                    pref_gpu, pref_evt = (None, None)
                    if cuda_ctx.enabled and si + 1 < len(shots):
                        ns, ne = shots[si + 1]
                        pref_gpu, pref_evt = cuda_ctx.prefetch_h2d(roi_crops[ns:ne])

                    def on_subshot_progress(sub_frac, _b=b_idx, _start=s_start, _end=s_end):
                        box_frac = (_start + (_end - _start) * sub_frac) / float(max(1, cur_len))
                        overall_frac = (_b + box_frac) / float(n_boxes)
                        on_chunk_subprogress(overall_frac)

                    part_out = _inpaint_with_oom_retry(
                        roi_frames_np=sub_rois,
                        flow_mask_base=fm_base,
                        mask_dilated_base=md_base,
                        fix_raft=fix_raft,
                        fix_flow_complete=fix_flow_complete,
                        model=model,
                        device=device,
                        use_half=use_half,
                        raft_iter=raft_iter,
                        neighbor_length=neighbor_length,
                        neighbor_stride=neighbor_stride,
                        ref_stride=ref_stride,
                        progress_callback=on_subshot_progress,
                        use_pinned_memory=use_pinned,
                        cuda_ctx=cuda_ctx,
                        prefetched_frames_gpu=cur_gpu,
                        prefetched_event=cur_evt,
                        enc_dec_batch_pixels=enc_dec_px,
                    )
                    parts.append(part_out)

                inpainted_per_box.append(
                    np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                )
                del roi_crops, parts

            write_start = 0
            if prev_overlap_list is not None:
                actual_overlap = min(len(prev_overlap_list[0]), cur_len)
                cut_in_overlap = [c for c in scene_cuts if 0 < c <= actual_overlap]
                first_overlap_cut = min(cut_in_overlap) if cut_in_overlap else actual_overlap
                for k in range(actual_overlap):
                    comps = []
                    for b_idx, bundle in enumerate(mask_bundles):
                        if k < first_overlap_cut:
                            weight = float(k + 1) / float(first_overlap_cut + 1)
                            blended = (
                                (1.0 - weight) * prev_overlap_list[b_idx][k]
                                + weight * inpainted_per_box[b_idx][k]
                            )
                        else:
                            blended = inpainted_per_box[b_idx][k]
                        comps.append((blended, bundle["roi_box"], bundle["blend_alpha"]))
                    writer.write_multi_composite_frame(chunk_full_frames[k], comps)
                    processed_frames += 1
                write_start = actual_overlap
                prev_overlap_list = None

            if has_more_chunks:
                write_end = max(write_start, cur_len - overlap)
                for k in range(write_start, write_end):
                    comps = [
                        (
                            inpainted_per_box[b_idx][k],
                            mask_bundles[b_idx]["roi_box"],
                            mask_bundles[b_idx]["blend_alpha"],
                        )
                        for b_idx in range(n_boxes)
                    ]
                    writer.write_multi_composite_frame(chunk_full_frames[k], comps)
                    processed_frames += 1

                tail_cuts = [c for c in scene_cuts if c >= write_end]
                if tail_cuts and tail_cuts[0] == write_end:
                    prev_overlap_list = None
                else:
                    prev_overlap_list = [
                        inpainted_per_box[b_idx][write_end:cur_len] for b_idx in range(n_boxes)
                    ]
            else:
                for k in range(write_start, cur_len):
                    comps = [
                        (
                            inpainted_per_box[b_idx][k],
                            mask_bundles[b_idx]["roi_box"],
                            mask_bundles[b_idx]["blend_alpha"],
                        )
                        for b_idx in range(n_boxes)
                    ]
                    writer.write_multi_composite_frame(chunk_full_frames[k], comps)
                    processed_frames += 1
                break
    finally:
        reader_stop.set()
        while True:
            try:
                chunk_queue.get_nowait()
            except queue.Empty:
                break
        reader_thread.join(timeout=5.0)
        writer.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if processed_frames <= 0:
        raise RuntimeError(f"Không xử lý được khung hình nào từ video: {video_path}")

    avg_fps = processed_frames / max(0.1, time.perf_counter() - t_infer_start)
    print(_PERF.summary(read_wait=read_wait, write_wait=writer.put_wait_seconds), flush=True)
    print(
        f"[ProPainter 3.0] Hoàn tất {n_boxes} vùng tĩnh độc lập ({total_scene_cuts} chuyển cảnh, "
        f"trung bình {avg_fps:.1f} fps, {enc_label}).",
        flush=True,
    )
    report_progress(
        96,
        f"Đã xử lý xong {processed_frames} khung hình ({n_boxes} vùng · {enc_label} · {avg_fps:.0f} fps); đang ghép âm thanh gốc...",
    )
    return output_video_path


def _run_ai_static_time_ranged_inpainting(
    video_path,
    output_video_path,
    propainter_dir,
    target_boxes,
    frame_ranges,
    width,
    height,
    fps,
    total_frames,
    chunk_size,
    overlap,
    mask_dilation,
    neighbor_length,
    neighbor_stride,
    ref_stride,
    raft_iter,
    use_fp16,
    auto_silhouette,
    hw_profile=None,
):
    """
    Chế độ AI 3.0 Tĩnh Theo Khoảng Giây (đơn & đa vùng):
    - Chia timeline theo các mốc ranh giới start_frame và end_frame + 1 để mỗi đoạn có tập active_boxes bất biến.
    - Đoạn active_boxes == []: đẩy thẳng khung hình gốc ra NVENC/QSV/AMF/x264 (0ms GPU AI, giữ 100% pixel gốc).
    - Đoạn active_boxes != []: chạy scene-cut + _cap_chunk_size_for_vram() + Pinned/Double-Stream chỉ trên
      đúng các vùng đang hoạt động, xử lý an toàn cả đoạn rất ngắn (1-4 khung hình).
    """
    import torch

    n_boxes = len(target_boxes)
    report_progress(
        1,
        f"AI 3.0: Đang phân tích viền logo & Alpha theo khoảng giây ({n_boxes} vùng)...",
    )
    has_cuda, device, short_gpu, device_label, use_half = _configure_ai_device(use_fp16, hw_profile)
    use_pinned = bool(getattr(hw_profile, "use_pinned_memory", False)) if hw_profile else False
    enc_dec_px = int(getattr(hw_profile, "enc_dec_batch_pixels", 2_000_000)) if hw_profile else 2_000_000
    cpu_workers = int(getattr(hw_profile, "cpu_workers", 4)) if hw_profile else 4
    pref_dec = getattr(hw_profile, "preferred_decoder", "pyav_auto") if hw_profile else "pyav_auto"
    cuda_ctx = _CudaDoubleStreamContext(
        device,
        use_pinned_memory=use_pinned,
        cuda_streams=getattr(hw_profile, "cuda_streams", 1) if hw_profile else 1,
    )

    segments, tail_active = _build_timeline_segments(frame_ranges, total_frames)
    need_ai = any(act for _, _, act in segments) or bool(tail_active)

    # Nạp mô hình ProPainter trên luồng phụ trong lúc CPU phân tích viền logo/Alpha các vùng song song
    model_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lunamedia-model-load")
    model_future = None
    try:
        if need_ai:
            model_future = model_pool.submit(load_propainter_models, propainter_dir, device, use_half)
        mask_bundles = _build_roi_masks_parallel(
            [
                dict(
                    width=width,
                    height=height,
                    box=b,
                    mask_path=None,
                    mask_dilation=mask_dilation,
                    video_path=video_path,
                    auto_silhouette=auto_silhouette,
                    num_samples=44,
                    start_sec=frame_ranges[idx]["start_sec"],
                    end_sec=frame_ranges[idx]["end_sec"],
                )
                for idx, b in enumerate(target_boxes)
            ]
        )
        for idx, bundle in enumerate(mask_bundles):
            prefix = f"[Vùng #{idx + 1}]" if n_boxes > 1 else ""
            _log_silhouette_and_alpha_info(bundle, prefix_tag=prefix)
    except BaseException:
        model_pool.shutdown(wait=True, cancel_futures=True)
        raise

    n_skip_segs = sum(1 for _, _, act in segments if not act)
    n_ai_segs = sum(1 for _, _, act in segments if act)
    print(
        f"[TimeRange] Chia dòng thời gian AI thành {len(segments)} đoạn: "
        f"{n_skip_segs} đoạn sạch (bỏ qua 0ms AI), {n_ai_segs} đoạn chạy ProPainter.",
        flush=True,
    )

    default_cs = (
        int(getattr(hw_profile, "default_chunk_size", 100 if has_cuda else 50))
        if hw_profile
        else (100 if has_cuda else 50)
    )
    base_chunk_size = default_cs if (chunk_size is None or chunk_size <= 0) else max(24, int(chunk_size))
    base_overlap = (8 if has_cuda else 6) if (overlap is None or overlap < 0) else int(overlap)

    fix_raft = fix_flow_complete = model = None
    gpu_masks = [None] * n_boxes
    if need_ai:
        report_progress(
            4,
            f"Đang nạp mô hình AI ProPainter 3.0 ({device_label}{', FP16' if use_half else ''})...",
        )
        try:
            fix_raft, fix_flow_complete, model = model_future.result()
        finally:
            model_pool.shutdown(wait=True)
        model_dtype = torch.float16 if use_half else torch.float32
        for idx, bundle in enumerate(mask_bundles):
            _, _, rw, rh = bundle["roi_box"]
            fm_base = (
                torch.from_numpy(bundle["flow_mask_np"])
                .to(device=device, dtype=model_dtype)
                .view(1, 1, 1, rh, rw)
            )
            md_base = (
                torch.from_numpy(bundle["mask_dilated_np"])
                .to(device=device, dtype=model_dtype)
                .view(1, 1, 1, rh, rw)
            )
            gpu_masks[idx] = (fm_base, md_base)
    else:
        model_pool.shutdown(wait=True)

    writer = StreamingVideoWriter(output_video_path, width, height, fps, hw_profile=hw_profile)
    enc_label = writer.encoder_label
    tier_tag = f"Hạng {hw_profile.tier} · " if hw_profile is not None else ""
    roi_summary = ", ".join(f"{b['roi_box'][2]}x{b['roi_box'][3]}" for b in mask_bundles)
    print(f"[ProPainter 3.0] Bộ mã hóa đầu ra: {enc_label} | ROI: {roi_summary}", flush=True)
    report_progress(
        8,
        f"Đã sẵn sàng AI 3.0 Theo Khoảng Giây ({tier_tag}{short_gpu} · {enc_label}) — {n_ai_segs} đoạn AI / {n_skip_segs} đoạn sạch",
    )

    processed_frames = 0
    total_scene_cuts = 0
    est_total = max(total_frames, 1)
    t_infer_start = time.perf_counter()
    _PERF.reset()
    # Pool luồng CPU chuẩn bị ROI (cắt + khử Alpha) cho các vùng song song với GPU
    roi_pool = ThreadPoolExecutor(
        max_workers=max(1, min(cpu_workers, n_boxes, 6)),
        thread_name_prefix="lunamedia-roi",
    )

    def _report_tr_progress(done_frames, detail_text):
        if total_frames > 0:
            pct = 8 + int(87 * min(done_frames, total_frames) / float(est_total))
            count_txt = f"{min(done_frames, total_frames)}/{total_frames} khung hình"
        else:
            pct = min(94, 8 + int(done_frames // 30))
            count_txt = f"{done_frames} khung hình"
        elapsed = max(0.1, time.perf_counter() - t_infer_start)
        live_fps = done_frames / elapsed
        fps_tag = f" · {live_fps:.0f} fps" if done_frames >= 16 else ""
        report_progress(
            pct,
            f"AI 3.0 Theo Khoảng Giây ({tier_tag}{short_gpu} · {enc_label}{fps_tag}): {detail_text} — {count_txt}",
        )

    def _process_active_segment_frames(pull_fn, push_front_fn, seg_len, active_boxes, seg_label):
        nonlocal processed_frames, total_scene_cuts
        seg_max_roi_area = max(
            mask_bundles[b]["roi_box"][2] * mask_bundles[b]["roi_box"][3] for b in active_boxes
        )
        seg_chunk = _cap_chunk_size_for_vram(base_chunk_size, seg_max_roi_area, has_cuda, hw_profile)
        free_ram = available_physical_memory()
        n_act = len(active_boxes)
        chunk_ram_needed = seg_chunk * (width * height * 3 + seg_max_roi_area * 32 * n_act)
        if free_ram and chunk_ram_needed > free_ram:
            seg_chunk = max(
                16,
                int(free_ram // max(1, (width * height * 3 + seg_max_roi_area * 32 * n_act) * 2)),
            )
        seg_overlap = min(base_overlap, max(2, seg_chunk // 4))
        tail_merge = seg_overlap + 10

        remaining = seg_len  # int hoặc None (tới EOF)
        carry_frames = []
        prev_overlap_list = None
        eof_reached = False

        while not eof_reached and (remaining is None or remaining > 0 or carry_frames):
            cur_frames = list(carry_frames)
            need = max(0, seg_chunk - len(cur_frames))
            if remaining is not None:
                need = min(remaining, need)
            if need > 0:
                pulled = pull_fn(need)
                cur_frames.extend(pulled)
                if remaining is not None:
                    remaining -= len(pulled)
                if len(pulled) < need:
                    eof_reached = True
                    remaining = 0

            if not cur_frames:
                break

            if not eof_reached:
                if remaining is not None and 0 < remaining <= tail_merge:
                    extra = pull_fn(remaining)
                    cur_frames.extend(extra)
                    remaining = 0
                elif remaining is None:
                    peek = pull_fn(tail_merge + 1)
                    if len(peek) <= tail_merge:
                        cur_frames.extend(peek)
                        eof_reached = True
                    else:
                        push_front_fn(peek)

            has_more = (remaining is None and not eof_reached) or (remaining is not None and remaining > 0)
            cur_len = len(cur_frames)
            # Với đoạn rất ngắn (<= seg_overlap + 2), không chia overlap
            eff_overlap = seg_overlap if (has_more and cur_len > seg_overlap + 2) else 0
            commit_len = cur_len - eff_overlap if has_more else cur_len

            # Gửi việc cắt ROI của mọi vùng đang hoạt động sang pool trước khi dò chuyển cảnh
            per_box_workers = max(1, cpu_workers // max(1, n_act))
            roi_futures = [
                roi_pool.submit(
                    _prepare_roi_crops,
                    cur_frames,
                    mask_bundles[b]["roi_box"],
                    mask_bundles[b]["alpha_params"],
                    per_box_workers,
                )
                for b in active_boxes
            ]
            scene_cuts = detect_scene_cuts(cur_frames)
            if scene_cuts:
                prev_ov_len = len(prev_overlap_list[0]) if prev_overlap_list else 0
                new_cuts = [
                    c for c in scene_cuts if (prev_overlap_list is None or c >= prev_ov_len)
                ]
                total_scene_cuts += len(new_cuts)

            shot_bounds = [0] + scene_cuts + [cur_len]
            base_done = processed_frames
            _report_tr_progress(base_done, seg_label)

            inpainted_per_act = []
            for a_pos, b_idx in enumerate(active_boxes):
                fm_base, md_base = gpu_masks[b_idx]
                with _PERF.stage("cpu"):
                    roi_crops = roi_futures[a_pos].result()
                roi_futures[a_pos] = None

                shots = [
                    (shot_bounds[si], shot_bounds[si + 1])
                    for si in range(len(shot_bounds) - 1)
                    if shot_bounds[si + 1] > shot_bounds[si]
                ]
                parts = []
                pref_gpu, pref_evt = (None, None)
                for si, (s_start, s_end) in enumerate(shots):
                    sub_rois = roi_crops[s_start:s_end]
                    cur_gpu, cur_evt = pref_gpu, pref_evt
                    pref_gpu, pref_evt = (None, None)
                    if cuda_ctx.enabled and si + 1 < len(shots):
                        ns, ne = shots[si + 1]
                        pref_gpu, pref_evt = cuda_ctx.prefetch_h2d(roi_crops[ns:ne])

                    def on_subshot_progress(sub_frac, _a=a_pos, _start=s_start, _end=s_end):
                        box_frac = (_start + (_end - _start) * sub_frac) / float(max(1, cur_len))
                        overall_frac = (_a + box_frac) / float(n_act)
                        _report_tr_progress(base_done + int(round(commit_len * overall_frac)), seg_label)

                    part_out = _inpaint_with_oom_retry(
                        roi_frames_np=sub_rois,
                        flow_mask_base=fm_base,
                        mask_dilated_base=md_base,
                        fix_raft=fix_raft,
                        fix_flow_complete=fix_flow_complete,
                        model=model,
                        device=device,
                        use_half=use_half,
                        raft_iter=raft_iter,
                        neighbor_length=neighbor_length,
                        neighbor_stride=neighbor_stride,
                        ref_stride=ref_stride,
                        progress_callback=on_subshot_progress,
                        use_pinned_memory=use_pinned,
                        cuda_ctx=cuda_ctx,
                        prefetched_frames_gpu=cur_gpu,
                        prefetched_event=cur_evt,
                        enc_dec_batch_pixels=enc_dec_px,
                    )
                    parts.append(part_out)

                inpainted_per_act.append(
                    np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                )
                del roi_crops, parts

            def _submit_frame(k_idx, rois_at_k):
                if n_act == 1:
                    b0 = active_boxes[0]
                    writer.write_composite_frame(
                        cur_frames[k_idx],
                        rois_at_k[0],
                        mask_bundles[b0]["roi_box"],
                        mask_bundles[b0]["blend_alpha"],
                    )
                else:
                    comps = [
                        (
                            rois_at_k[a_pos],
                            mask_bundles[b_idx]["roi_box"],
                            mask_bundles[b_idx]["blend_alpha"],
                        )
                        for a_pos, b_idx in enumerate(active_boxes)
                    ]
                    writer.write_multi_composite_frame(cur_frames[k_idx], comps)

            write_start = 0
            if prev_overlap_list is not None:
                actual_ov = min(len(prev_overlap_list[0]), cur_len)
                cut_in_ov = [c for c in scene_cuts if 0 < c <= actual_ov]
                first_cut = min(cut_in_ov) if cut_in_ov else actual_ov
                for k in range(actual_ov):
                    blended_list = []
                    for a_pos in range(n_act):
                        if k < first_cut:
                            w_ov = float(k + 1) / float(first_cut + 1)
                            blended_list.append(
                                (1.0 - w_ov) * prev_overlap_list[a_pos][k]
                                + w_ov * inpainted_per_act[a_pos][k]
                            )
                        else:
                            blended_list.append(inpainted_per_act[a_pos][k])
                    _submit_frame(k, blended_list)
                    processed_frames += 1
                write_start = actual_ov
                prev_overlap_list = None

            if has_more and eff_overlap > 0:
                write_end = max(write_start, cur_len - eff_overlap)
                for k in range(write_start, write_end):
                    _submit_frame(k, [inpainted_per_act[a_pos][k] for a_pos in range(n_act)])
                    processed_frames += 1
                carry_frames = cur_frames[write_end:cur_len]
                tail_cuts = [c for c in scene_cuts if c >= write_end]
                if tail_cuts and tail_cuts[0] == write_end:
                    prev_overlap_list = None
                else:
                    prev_overlap_list = [
                        inpainted_per_act[a_pos][write_end:cur_len] for a_pos in range(n_act)
                    ]
            else:
                for k in range(write_start, cur_len):
                    _submit_frame(k, [inpainted_per_act[a_pos][k] for a_pos in range(n_act)])
                    processed_frames += 1
                carry_frames = []
                if not has_more:
                    break

    reader = None
    try:
        # Giải mã trên luồng nền (NVDEC cuvid khi có + đệm theo HardwareProfile)
        tr_prefetch = (
            int(getattr(hw_profile, "prefetch_frames", 0) or 0)
            if hw_profile is not None
            else 0
        )
        buf_frames = (
            max(16, tr_prefetch)
            if tr_prefetch > 0
            else compute_prefetch_frames(width, height, chunk_hint=base_chunk_size)
        )
        reader = PrefetchFrameReader(
            video_path,
            max_buffer_frames=buf_frames,
            name="lunamedia-timerange-reader",
            preferred_decoder=pref_dec,
        )
        pull_frames = reader.pull
        push_front = reader.push_front

        n_segs = len(segments)
        for seg_idx, (seg_start, seg_end, active_boxes) in enumerate(segments, start=1):
            seg_len = None if seg_end is None else (seg_end - seg_start)
            if seg_len is not None and seg_len <= 0:
                continue

            if not active_boxes:
                skip_label = f"Đoạn {seg_idx}/{n_segs} (sạch — giữ nguyên gốc)"
                _report_tr_progress(processed_frames, skip_label)
                pulled_cnt = 0
                while seg_len is None or pulled_cnt < seg_len:
                    got = pull_frames(1)
                    if not got:
                        break
                    writer.write_frame(got[0])
                    processed_frames += 1
                    pulled_cnt += 1
                    if processed_frames % 40 == 0:
                        _report_tr_progress(processed_frames, skip_label)
            else:
                act_lbl = ",".join(f"#{b + 1}" for b in active_boxes)
                seg_label = f"Đoạn {seg_idx}/{n_segs} (AI vùng {act_lbl})"
                _process_active_segment_frames(
                    pull_frames, push_front, seg_len, active_boxes, seg_label
                )

        # Xử lý các khung hình dư nếu độ dài stream thực tế lớn hơn metadata total_frames
        trailing = pull_frames(1)
        if trailing:
            push_front(trailing)
            if tail_active:
                act_lbl = ",".join(f"#{b + 1}" for b in tail_active)
                _process_active_segment_frames(
                    pull_frames, push_front, None, tail_active, f"Đoạn cuối (AI vùng {act_lbl})"
                )
            else:
                while True:
                    got = pull_frames(1)
                    if not got:
                        break
                    writer.write_frame(got[0])
                    processed_frames += 1
    finally:
        if reader is not None:
            reader.close()
        roi_pool.shutdown(wait=True, cancel_futures=True)
        writer.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if processed_frames <= 0:
        raise RuntimeError(f"Không xử lý được khung hình nào từ video: {video_path}")

    avg_fps = processed_frames / max(0.1, time.perf_counter() - t_infer_start)
    print(
        _PERF.summary(read_wait=reader.wait_seconds, write_wait=writer.put_wait_seconds),
        flush=True,
    )
    print(
        f"[ProPainter 3.0] Hoàn tất AI Theo Khoảng Giây ({processed_frames} khung hình, "
        f"{total_scene_cuts} chuyển cảnh, trung bình {avg_fps:.1f} fps, {enc_label}).",
        flush=True,
    )
    report_progress(
        96,
        f"Đã xử lý xong {processed_frames} khung hình ({enc_label} · {avg_fps:.0f} fps); đang ghép âm thanh gốc...",
    )
    return output_video_path


def _run_ai_dynamic_inpainting(
    video_path,
    output_video_path,
    propainter_dir,
    target_boxes,
    width,
    height,
    fps,
    total_frames,
    chunk_size,
    overlap,
    mask_dilation,
    neighbor_length,
    neighbor_stride,
    ref_stride,
    raft_iter,
    use_fp16,
    auto_silhouette,
    ref_time=1.0,
    frame_ranges=None,
    hw_profile=None,
    track_json=None,
):
    """
    Chế độ AI 3.0 Watermark Động (--mode ai --tracking dynamic):
    - Quét quỹ đạo 1 lượt bằng Hybrid GPU FFT / OpenCV Edge-NCC Tracker (giới hạn trong time_ranges nếu có).
    - Trích xuất Auto-Silhouette + Inverse Alpha từ các patch đã căn chỉnh (aligned samples).
    - Phân đoạn skip (giữ 100% khung gốc), static (ROI gọn ~160x160 + overlap + scene-cut),
      moving (micro-chunk Adaptive Union ROI <= 352x352 + mặt nạ động riêng từng khung hình!).
    """
    import torch

    report_progress(1, "AI 3.0: Đang kiểm tra GPU và khởi chạy bộ dò watermark động...")
    has_cuda, device, short_gpu, device_label, use_half = _configure_ai_device(use_fp16, hw_profile)
    use_pinned = bool(getattr(hw_profile, "use_pinned_memory", False)) if hw_profile else False
    enc_dec_px = int(getattr(hw_profile, "enc_dec_batch_pixels", 2_000_000)) if hw_profile else 2_000_000
    pref_dec = getattr(hw_profile, "preferred_decoder", "pyav_auto") if hw_profile else "pyav_auto"
    pref_buf = getattr(hw_profile, "prefetch_frames", None) if hw_profile else None
    cuda_ctx = _CudaDoubleStreamContext(
        device,
        use_pinned_memory=use_pinned,
        cuda_streams=getattr(hw_profile, "cuda_streams", 1) if hw_profile else 1,
    )

    if chunk_size is None or chunk_size <= 0:
        chunk_size = (
            int(getattr(hw_profile, "default_chunk_size", 100 if has_cuda else 50))
            if hw_profile
            else (100 if has_cuda else 50)
        )
    else:
        chunk_size = max(24, int(chunk_size))
    est_max_roi_area = max(
        (compute_roi_box(width, height, *b)[2] * compute_roi_box(width, height, *b)[3])
        for b in target_boxes
    )
    chunk_size = _cap_chunk_size_for_vram(chunk_size, est_max_roi_area, has_cuda, hw_profile)

    if overlap is None or overlap < 0:
        overlap = 8 if has_cuda else 6
    overlap = min(int(overlap), max(2, chunk_size // 4))

    def on_track_progress(frac, f_idx, est_tot):
        pct = 1 + int(9 * frac)
        report_progress(
            pct,
            f"AI 3.0 ({short_gpu}): Đang dò vị trí watermark động ({f_idx}/{est_tot} khung hình)...",
        )

    track_time_ranges = (
        [(r["start_f"], r["end_f"]) for r in frame_ranges] if frame_ranges is not None else None
    )
    _PERF.reset()
    # Nạp mô hình ProPainter trên luồng phụ trong lúc dò vị trí watermark (decode + so khớp)
    model_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lunamedia-model-load")
    model_future = model_pool.submit(load_propainter_models, propainter_dir, device, use_half)
    t_track = time.perf_counter()
    try:
        track_results = None
        if track_json and Path(track_json).is_file():
            try:
                _, cached_tracks = load_track_cache(track_json)
                if cached_tracks:
                    track_results = cached_tracks
                    report_progress(10, f"AI 3.0 ({short_gpu}): Đã nạp sẵn tọa độ watermark theo thời gian (bỏ qua bước dò lại)...")
            except Exception as exc:
                report_warning(f"Không nạp được track cache ({exc}); chuyển sang dò trực tiếp.")
        if track_results is None:
            track_results = track_watermarks_across_video(
                video_path=video_path,
                ref_time_sec=ref_time,
                boxes=target_boxes,
                device=device,
                progress_cb=on_track_progress,
                time_ranges=track_time_ranges,
                preferred_decoder=pref_dec,
                prefetch_frames=pref_buf,
            )
    except BaseException:
        model_pool.shutdown(wait=True, cancel_futures=True)
        raise
    _PERF.add("dò vị trí", time.perf_counter() - t_track)

    local_templates = []
    segments_per_box = []
    total_present = 0
    for tr_res in track_results:
        tmpl = _build_local_template_from_track(
            tr_res, mask_dilation=mask_dilation, auto_silhouette=auto_silhouette
        )
        segs = segment_trajectory(
            tr_res.tracks, width, height, max_roi_side=352, max_chunk_len=chunk_size
        )
        local_templates.append(tmpl)
        segments_per_box.append(segs)
        total_present = max(total_present, tr_res.present_frames)
        _log_dynamic_track_summary(tr_res, tmpl, segments=segs)

    if total_present == 0:
        import shutil

        report_warning("Không phát hiện watermark nào khớp với mẫu đã chọn; sao chép nguyên video gốc không cần mã hóa lại.")
        shutil.copy2(video_path, output_video_path)
        report_progress(96, "Siêu Tốc 3.0: Đã bỏ qua toàn bộ khung sạch; đang đóng gói đầu ra...")
        return output_video_path

    tracked_len = len(track_results[0].tracks) if track_results else 0
    est_total = max(total_frames, tracked_len, 1)

    report_progress(
        11,
        f"Đang nạp mô hình AI ProPainter 3.0 ({device_label}{', FP16' if use_half else ''})...",
    )
    try:
        fix_raft, fix_flow_complete, model = model_future.result()
    finally:
        model_pool.shutdown(wait=True)
    model_dtype = torch.float16 if use_half else torch.float32

    writer = StreamingVideoWriter(output_video_path, width, height, fps, hw_profile=hw_profile)
    enc_label = writer.encoder_label
    tier_tag = f"Hạng {hw_profile.tier} · " if hw_profile is not None else ""
    print(f"[ProPainter 3.0] Bộ mã hóa đầu ra: {enc_label}", flush=True)
    report_progress(
        14,
        f"Đã nạp AI 3.0 Động ({tier_tag}{short_gpu} · {enc_label}) — bắt đầu xử lý từng phân đoạn...",
    )

    processed_frames = 0
    total_scene_cuts = 0
    t_infer_start = time.perf_counter()

    def _report_dyn_progress(done_frames, detail_text):
        pct = 14 + int(81 * min(done_frames, est_total) / float(est_total))
        elapsed = max(0.1, time.perf_counter() - t_infer_start)
        live_fps = done_frames / elapsed
        fps_tag = f" · {live_fps:.0f} fps" if done_frames >= 16 else ""
        report_progress(
            pct,
            f"Đang xử lý AI 3.0 Động ({tier_tag}{short_gpu} · {enc_label}{fps_tag}): "
            f"{detail_text} ({min(done_frames, est_total)}/{est_total} khung hình)",
        )

    def _build_static_seg_masks(tmpl, sx, sy):
        mpad = tmpl["mpad"]
        rtx, rty, rtw, rth = tmpl["tight_rel_box"]
        if tmpl["silhouette_info"]["silhouette_used"]:
            roi_box = compute_roi_box(width, height, sx + rtx, sy + rty, rtw, rth)
        else:
            roi_box = compute_roi_box(width, height, sx, sy, tmpl["bw"], tmpl["bh"])
        rx, ry, rw, rh = roi_box

        flow_np = np.zeros((rh, rw), dtype=np.float32)
        dil_np = np.zeros((rh, rw), dtype=np.float32)
        blend_np = np.zeros((rh, rw, 1), dtype=np.float32)
        _stamp_array(flow_np, tmpl["local_flow_mask"], sx - rx - mpad, sy - ry - mpad, mode="max")
        _stamp_array(dil_np, tmpl["local_dilated_mask"], sx - rx - mpad, sy - ry - mpad, mode="max")
        _stamp_array(blend_np, tmpl["local_blend_alpha"], sx - rx - mpad, sy - ry - mpad, mode="max")

        fm_base = torch.from_numpy(flow_np).to(device=device, dtype=model_dtype).view(1, 1, 1, rh, rw)
        md_base = torch.from_numpy(dil_np).to(device=device, dtype=model_dtype).view(1, 1, 1, rh, rw)
        return roi_box, fm_base, md_base, blend_np

    def _run_moving_segment_on_frames(seg_frames, roi_box, positions, tmpl, seg_label, base_done):
        nonlocal total_scene_cuts
        actual_len = len(seg_frames)
        if actual_len == 0:
            return None, None
        rx, ry, rw, rh = roi_box
        mpad = tmpl["mpad"]

        roi_crops = []
        flow_masks_np = np.zeros((actual_len, rh, rw), dtype=np.float32)
        masks_dilated_np = np.zeros((actual_len, rh, rw), dtype=np.float32)
        blend_alphas = []

        t_prep = time.perf_counter()
        for j in range(actual_len):
            px, py = positions[j]
            crop = _apply_local_inverse_alpha(
                seg_frames[j][ry : ry + rh, rx : rx + rw], tmpl, px - rx, py - ry
            )
            roi_crops.append(crop)
            _stamp_array(flow_masks_np[j], tmpl["local_flow_mask"], px - rx - mpad, py - ry - mpad, mode="max")
            _stamp_array(
                masks_dilated_np[j], tmpl["local_dilated_mask"], px - rx - mpad, py - ry - mpad, mode="max"
            )
            ba = np.zeros((rh, rw, 1), dtype=np.float32)
            _stamp_array(ba, tmpl["local_blend_alpha"], px - rx - mpad, py - ry - mpad, mode="max")
            blend_alphas.append(ba)
        _PERF.add("cpu", time.perf_counter() - t_prep)

        scene_cuts = detect_scene_cuts(seg_frames)
        total_scene_cuts += len(scene_cuts)
        shot_bounds = [0] + scene_cuts + [actual_len]

        shots = [
            (shot_bounds[si], shot_bounds[si + 1])
            for si in range(len(shot_bounds) - 1)
            if shot_bounds[si + 1] > shot_bounds[si]
        ]
        parts = []
        pref_gpu, pref_evt = (None, None)
        for si, (s_start, s_end) in enumerate(shots):
            sub_rois = roi_crops[s_start:s_end]
            cur_gpu, cur_evt = pref_gpu, pref_evt
            pref_gpu, pref_evt = (None, None)
            if cuda_ctx.enabled and si + 1 < len(shots):
                ns, ne = shots[si + 1]
                pref_gpu, pref_evt = cuda_ctx.prefetch_h2d(roi_crops[ns:ne])

            pf_flow = torch.from_numpy(flow_masks_np[s_start:s_end]).unsqueeze(0).unsqueeze(2)
            pf_dil = torch.from_numpy(masks_dilated_np[s_start:s_end]).unsqueeze(0).unsqueeze(2)

            def on_sub_progress(sub_frac, _start=s_start, _end=s_end):
                est_done = base_done + int(round(_start + (_end - _start) * sub_frac))
                _report_dyn_progress(est_done, seg_label)

            part_out = _inpaint_with_oom_retry(
                roi_frames_np=sub_rois,
                flow_mask_base=None,
                mask_dilated_base=None,
                fix_raft=fix_raft,
                fix_flow_complete=fix_flow_complete,
                model=model,
                device=device,
                use_half=use_half,
                raft_iter=raft_iter,
                neighbor_length=neighbor_length,
                neighbor_stride=neighbor_stride,
                ref_stride=ref_stride,
                progress_callback=on_sub_progress,
                per_frame_flow_masks=pf_flow,
                per_frame_masks_dilated=pf_dil,
                use_pinned_memory=use_pinned,
                cuda_ctx=cuda_ctx,
                prefetched_frames_gpu=cur_gpu,
                prefetched_event=cur_evt,
                enc_dec_batch_pixels=enc_dec_px,
            )
            parts.append(part_out)

        inpainted_rois = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        return inpainted_rois, blend_alphas

    try:
        # Giải mã trên luồng nền (NVDEC cuvid khi có + đệm theo HardwareProfile)
        dyn_buf = (
            max(16, int(pref_buf))
            if (pref_buf is not None and int(pref_buf) > 0)
            else compute_prefetch_frames(width, height, chunk_hint=chunk_size)
        )
        with PrefetchFrameReader(
            video_path,
            max_buffer_frames=dyn_buf,
            name="lunamedia-dynamic-reader",
            preferred_decoder=pref_dec,
        ) as reader:
            frame_iter = iter(reader)
            pull_frames = reader.pull

            if len(track_results) == 1:
                tmpl = local_templates[0]
                segments = segments_per_box[0]
                n_segs = len(segments)

                for seg_idx, seg in enumerate(segments, start=1):
                    seg_len = seg.end - seg.start
                    if seg_len <= 0:
                        continue

                    if seg.kind == "skip":
                        _report_dyn_progress(
                            processed_frames, f"Đoạn {seg_idx}/{n_segs} (logo ẩn — giữ nguyên gốc)"
                        )
                        for _ in range(seg_len):
                            try:
                                frame = next(frame_iter)
                            except StopIteration:
                                break
                            writer.write_frame(frame)
                            processed_frames += 1
                            if processed_frames % 40 == 0:
                                _report_dyn_progress(
                                    processed_frames,
                                    f"Đoạn {seg_idx}/{n_segs} (logo ẩn — giữ nguyên gốc)",
                                )
                        continue

                    if seg.kind == "static":
                        sx, sy = seg.static_pos
                        roi_box, fm_base, md_base, blend_alpha = _build_static_seg_masks(tmpl, sx, sy)
                        rx, ry, rw, rh = roi_box
                        seg_label = f"Đoạn {seg_idx}/{n_segs} tĩnh ({rw}x{rh}px)"

                        remaining = seg_len
                        carry_frames = []
                        prev_overlap_rois = None
                        tail_merge = overlap + 10

                        while remaining > 0 or carry_frames:
                            cur_frames = list(carry_frames)
                            need = min(remaining, max(0, chunk_size - len(cur_frames)))
                            if need > 0:
                                pulled = pull_frames(need)
                                cur_frames.extend(pulled)
                                remaining -= len(pulled)
                                if len(pulled) < need:
                                    remaining = 0

                            if not cur_frames:
                                break

                            if remaining > 0 and remaining <= tail_merge:
                                extra = pull_frames(remaining)
                                cur_frames.extend(extra)
                                remaining = 0

                            has_more = remaining > 0
                            cur_len = len(cur_frames)
                            commit_len = cur_len - overlap if has_more else cur_len

                            roi_crops = [
                                _apply_local_inverse_alpha(
                                    f[ry : ry + rh, rx : rx + rw], tmpl, sx - rx, sy - ry
                                )
                                for f in cur_frames
                            ]
                            scene_cuts = detect_scene_cuts(cur_frames)
                            if scene_cuts:
                                new_cuts = [
                                    c
                                    for c in scene_cuts
                                    if (prev_overlap_rois is None or c >= len(prev_overlap_rois))
                                ]
                                total_scene_cuts += len(new_cuts)
                            shot_bounds = [0] + scene_cuts + [cur_len]

                            parts = []
                            base_done = processed_frames
                            for s_idx in range(len(shot_bounds) - 1):
                                s_start = shot_bounds[s_idx]
                                s_end = shot_bounds[s_idx + 1]
                                if s_end <= s_start:
                                    continue
                                sub_rois = roi_crops[s_start:s_end]

                                def on_sub(sub_frac, _start=s_start, _end=s_end):
                                    frac = (_start + (_end - _start) * sub_frac) / float(max(1, cur_len))
                                    _report_dyn_progress(
                                        base_done + int(round(commit_len * frac)), seg_label
                                    )

                                part_out = _inpaint_with_oom_retry(
                                    roi_frames_np=sub_rois,
                                    flow_mask_base=fm_base,
                                    mask_dilated_base=md_base,
                                    fix_raft=fix_raft,
                                    fix_flow_complete=fix_flow_complete,
                                    model=model,
                                    device=device,
                                    use_half=use_half,
                                    raft_iter=raft_iter,
                                    neighbor_length=neighbor_length,
                                    neighbor_stride=neighbor_stride,
                                    ref_stride=ref_stride,
                                    progress_callback=on_sub,
                                    use_pinned_memory=use_pinned,
                                    cuda_ctx=cuda_ctx,
                                    enc_dec_batch_pixels=enc_dec_px,
                                )
                                parts.append(part_out)

                            inpainted_rois = (
                                np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                            )
                            del roi_crops, parts

                            write_start = 0
                            if prev_overlap_rois is not None:
                                actual_ov = min(len(prev_overlap_rois), cur_len)
                                cut_in_ov = [c for c in scene_cuts if 0 < c <= actual_ov]
                                first_cut = min(cut_in_ov) if cut_in_ov else actual_ov
                                for k in range(actual_ov):
                                    if k < first_cut:
                                        w_ov = float(k + 1) / float(first_cut + 1)
                                        blended = (
                                            (1.0 - w_ov) * prev_overlap_rois[k]
                                            + w_ov * inpainted_rois[k]
                                        )
                                    else:
                                        blended = inpainted_rois[k]
                                    writer.write_composite_frame(
                                        cur_frames[k], blended, roi_box, blend_alpha
                                    )
                                    processed_frames += 1
                                write_start = actual_ov
                                prev_overlap_rois = None

                            if has_more:
                                write_end = max(write_start, cur_len - overlap)
                                for k in range(write_start, write_end):
                                    writer.write_composite_frame(
                                        cur_frames[k], inpainted_rois[k], roi_box, blend_alpha
                                    )
                                    processed_frames += 1
                                carry_frames = cur_frames[write_end:cur_len]
                                tail_cuts = [c for c in scene_cuts if c >= write_end]
                                if tail_cuts and tail_cuts[0] == write_end:
                                    prev_overlap_rois = None
                                else:
                                    prev_overlap_rois = inpainted_rois[write_end:cur_len]
                            else:
                                for k in range(write_start, cur_len):
                                    writer.write_composite_frame(
                                        cur_frames[k], inpainted_rois[k], roi_box, blend_alpha
                                    )
                                    processed_frames += 1
                                carry_frames = []
                                break
                        continue

                    if seg.kind == "moving":
                        seg_frames = pull_frames(seg_len)
                        actual_len = len(seg_frames)
                        if actual_len == 0:
                            break
                        rx, ry, rw, rh = seg.roi_box
                        seg_label = f"Đoạn {seg_idx}/{n_segs} trôi ({rw}x{rh}px)"
                        _report_dyn_progress(processed_frames, seg_label)

                        inpainted_rois, blend_alphas = _run_moving_segment_on_frames(
                            seg_frames,
                            seg.roi_box,
                            seg.positions[:actual_len],
                            tmpl,
                            seg_label,
                            processed_frames,
                        )
                        for k in range(actual_len):
                            writer.write_composite_frame(
                                seg_frames[k], inpainted_rois[k], seg.roi_box, blend_alphas[k]
                            )
                            processed_frames += 1

                # Ghi nốt các khung hình dư nếu độ dài stream lệch nhẹ so với track
                for trailing_frame in frame_iter:
                    writer.write_frame(trailing_frame)
                    processed_frames += 1
            else:
                # Đa vùng watermark động: đọc cửa sổ chunk_size khung hình, xử lý từng vùng độc lập trên ROI riêng
                win_start = 0
                n_boxes = len(track_results)
                while True:
                    win_frames = pull_frames(chunk_size)
                    if not win_frames:
                        break
                    win_len = len(win_frames)
                    win_end = win_start + win_len
                    win_label = f"{n_boxes} vùng động"

                    for b_idx in range(n_boxes):
                        tracks_k = track_results[b_idx].tracks
                        if win_start >= len(tracks_k):
                            continue
                        sub_tracks = tracks_k[win_start : min(win_end, len(tracks_k))]
                        if not sub_tracks:
                            continue
                        tmpl = local_templates[b_idx]
                        sub_segs = segment_trajectory(
                            sub_tracks, width, height, max_roi_side=352, max_chunk_len=chunk_size
                        )
                        for seg in sub_segs:
                            if seg.kind == "skip":
                                continue
                            s_frames = win_frames[seg.start : seg.end]
                            if not s_frames:
                                continue
                            if seg.kind == "static":
                                sx, sy = seg.static_pos
                                roi_box, fm_base, md_base, blend_alpha = _build_static_seg_masks(
                                    tmpl, sx, sy
                                )
                                rx, ry, rw, rh = roi_box
                                roi_crops = [
                                    _apply_local_inverse_alpha(
                                        f[ry : ry + rh, rx : rx + rw], tmpl, sx - rx, sy - ry
                                    )
                                    for f in s_frames
                                ]
                                scuts = detect_scene_cuts(s_frames)
                                total_scene_cuts += len(scuts)
                                sbounds = [0] + scuts + [len(s_frames)]
                                parts = []
                                for si in range(len(sbounds) - 1):
                                    sa, sb = sbounds[si], sbounds[si + 1]
                                    if sb <= sa:
                                        continue
                                    parts.append(
                                        _inpaint_with_oom_retry(
                                            roi_frames_np=roi_crops[sa:sb],
                                            flow_mask_base=fm_base,
                                            mask_dilated_base=md_base,
                                            fix_raft=fix_raft,
                                            fix_flow_complete=fix_flow_complete,
                                            model=model,
                                            device=device,
                                            use_half=use_half,
                                            raft_iter=raft_iter,
                                            neighbor_length=neighbor_length,
                                            neighbor_stride=neighbor_stride,
                                            ref_stride=ref_stride,
                                            use_pinned_memory=use_pinned,
                                            cuda_ctx=cuda_ctx,
                                            enc_dec_batch_pixels=enc_dec_px,
                                        )
                                    )
                                inp_rois = (
                                    np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                                )
                                for j in range(len(s_frames)):
                                    composite_roi_into_frame(
                                        s_frames[j], inp_rois[j], roi_box, blend_alpha
                                    )
                            elif seg.kind == "moving":
                                inp_rois, b_alphas = _run_moving_segment_on_frames(
                                    s_frames,
                                    seg.roi_box,
                                    seg.positions[: len(s_frames)],
                                    tmpl,
                                    f"Vùng #{b_idx + 1} trôi",
                                    processed_frames,
                                )
                                for j in range(len(s_frames)):
                                    composite_roi_into_frame(
                                        s_frames[j], inp_rois[j], seg.roi_box, b_alphas[j]
                                    )

                    for frame in win_frames:
                        writer.write_frame(frame)
                        processed_frames += 1
                    _report_dyn_progress(processed_frames, win_label)
                    win_start = win_end
    finally:
        writer.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if processed_frames <= 0:
        raise RuntimeError(f"Không xử lý được khung hình nào từ video: {video_path}")

    avg_fps = processed_frames / max(0.1, time.perf_counter() - t_infer_start)
    print(
        _PERF.summary(read_wait=reader.wait_seconds, write_wait=writer.put_wait_seconds),
        flush=True,
    )
    print(
        f"[ProPainter 3.0] Hoàn tất xử lý AI Động ({processed_frames} khung hình, "
        f"{total_scene_cuts} chuyển cảnh, trung bình {avg_fps:.1f} fps, {enc_label}).",
        flush=True,
    )
    report_progress(
        96,
        f"Đã xử lý xong {processed_frames} khung hình ({enc_label} · {avg_fps:.0f} fps); đang ghép âm thanh gốc...",
    )
    return output_video_path


def run_roi_chunked_inpainting(
    video_path,
    output_video_path,
    propainter_dir=None,
    box=None,
    boxes=None,
    time_ranges=None,
    mask_path=None,
    chunk_size=None,
    overlap=None,
    mask_dilation=4,
    neighbor_length=None,
    neighbor_stride=None,
    ref_stride=None,
    raft_iter=None,
    use_fp16=None,
    auto_silhouette=True,
    tracking="static",
    ref_time=1.0,
    hw_profile=None,
    perf_profile="auto",
    track_json=None,
):
    """
    Chế độ AI 3.0 Tốc Độ Cao (Alpha-Aware & Contour-Guided ProPainter 3.0 + Zero-Stall Pipeline):
    - Hỗ trợ watermark tĩnh (1 hoặc nhiều vùng ROI độc lập, kèm khoảng giây từng vùng) lẫn watermark động.
    - Tích hợp HardwareProfile 5 hạng máy, NVDEC, Pinned Memory, 2 CUDA Streams, Coarse-to-Fine 0.5x RAFT,
      Shared RAFT fnet/cnet, PyTorch 2.6 Flash/SDPA + Cached FFN Normalizer, và HW Encoder đa nền tảng.
    """
    import torch

    video_path = Path(video_path).resolve()
    output_video_path = Path(output_video_path).resolve()
    propainter_dir = Path(propainter_dir).resolve() if propainter_dir else ensure_propainter_ready()

    if hw_profile is None:
        hw_profile = get_hardware_profile(perf_profile=perf_profile)
        log_hardware_profile(hw_profile)

    tracking = (tracking or "static").strip().lower()
    total_frames, width, height, fps = probe_video(video_path)
    if width <= 0 or height <= 0:
        raise ValueError(f"Không xác định được kích thước khung hình của video: {video_path}")

    target_boxes, norm_time_ranges = _normalize_boxes_and_time_ranges(
        box, boxes, time_ranges, width, height
    )
    frame_ranges, has_any_limit = _resolve_frame_ranges(norm_time_ranges, total_frames, fps)
    if has_any_limit:
        _log_time_ranges(frame_ranges, total_frames)

    custom_mask_exists = bool(mask_path and Path(mask_path).is_file())
    has_track_cache = bool(track_json and Path(track_json).is_file())

    if (tracking == "dynamic" or has_track_cache) and target_boxes and not custom_mask_exists:
        return _run_ai_dynamic_inpainting(
            video_path=video_path,
            output_video_path=output_video_path,
            propainter_dir=propainter_dir,
            target_boxes=target_boxes,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            chunk_size=chunk_size,
            overlap=overlap,
            mask_dilation=mask_dilation,
            neighbor_length=neighbor_length,
            neighbor_stride=neighbor_stride,
            ref_stride=ref_stride,
            raft_iter=raft_iter,
            use_fp16=use_fp16,
            auto_silhouette=auto_silhouette,
            ref_time=ref_time,
            frame_ranges=frame_ranges if has_any_limit else None,
            hw_profile=hw_profile,
            track_json=track_json,
        )

    if has_any_limit and target_boxes and not custom_mask_exists:
        return _run_ai_static_time_ranged_inpainting(
            video_path=video_path,
            output_video_path=output_video_path,
            propainter_dir=propainter_dir,
            target_boxes=target_boxes,
            frame_ranges=frame_ranges,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            chunk_size=chunk_size,
            overlap=overlap,
            mask_dilation=mask_dilation,
            neighbor_length=neighbor_length,
            neighbor_stride=neighbor_stride,
            ref_stride=ref_stride,
            raft_iter=raft_iter,
            use_fp16=use_fp16,
            auto_silhouette=auto_silhouette,
            hw_profile=hw_profile,
        )

    if len(target_boxes) > 1 and not custom_mask_exists:
        return _run_ai_multibox_static_inpainting(
            video_path=video_path,
            output_video_path=output_video_path,
            propainter_dir=propainter_dir,
            target_boxes=target_boxes,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            chunk_size=chunk_size,
            overlap=overlap,
            mask_dilation=mask_dilation,
            neighbor_length=neighbor_length,
            neighbor_stride=neighbor_stride,
            ref_stride=ref_stride,
            raft_iter=raft_iter,
            use_fp16=use_fp16,
            auto_silhouette=auto_silhouette,
            hw_profile=hw_profile,
        )

    single_box = target_boxes[0] if target_boxes else box
    report_progress(1, "AI 3.0: Đang kiểm tra GPU và phân tích viền logo + bản đồ Alpha...")
    has_cuda, device, short_gpu, device_label, use_half = _configure_ai_device(use_fp16, hw_profile)
    use_pinned = bool(getattr(hw_profile, "use_pinned_memory", False)) if hw_profile else False
    enc_dec_px = int(getattr(hw_profile, "enc_dec_batch_pixels", 2_000_000)) if hw_profile else 2_000_000
    cpu_workers = int(getattr(hw_profile, "cpu_workers", 4)) if hw_profile else 4
    pref_dec = getattr(hw_profile, "preferred_decoder", "pyav_auto") if hw_profile else "pyav_auto"
    cuda_ctx = _CudaDoubleStreamContext(
        device,
        use_pinned_memory=use_pinned,
        cuda_streams=getattr(hw_profile, "cuda_streams", 1) if hw_profile else 1,
    )

    mask_bundle = build_roi_masks(
        width=width,
        height=height,
        box=single_box,
        mask_path=mask_path,
        mask_dilation=mask_dilation,
        video_path=video_path,
        auto_silhouette=auto_silhouette,
        num_samples=44,
    )
    _log_silhouette_and_alpha_info(mask_bundle)

    roi_box = mask_bundle["roi_box"]
    rx, ry, rw, rh = roi_box
    flow_mask_np = mask_bundle["flow_mask_np"]
    mask_dilated_np = mask_bundle["mask_dilated_np"]
    blend_alpha = mask_bundle["blend_alpha"]
    alpha_params = mask_bundle["alpha_params"]

    if chunk_size is None or chunk_size <= 0:
        chunk_size = (
            int(getattr(hw_profile, "default_chunk_size", 100 if has_cuda else 50))
            if hw_profile
            else (100 if has_cuda else 50)
        )
    else:
        chunk_size = max(24, int(chunk_size))
    chunk_size = _cap_chunk_size_for_vram(chunk_size, rw * rh, has_cuda, hw_profile)

    if overlap is None or overlap < 0:
        overlap = 8 if has_cuda else 6
    overlap = min(int(overlap), max(2, chunk_size // 4))
    step = chunk_size - overlap

    free_ram = available_physical_memory()
    chunk_ram_needed = chunk_size * (width * height * 3 + rw * rh * 32)
    if free_ram and chunk_ram_needed > free_ram:
        chunk_size = max(20, int(free_ram // max(1, (width * height * 3 + rw * rh * 32) * 2)))
        overlap = min(overlap, max(2, chunk_size // 4))
        step = chunk_size - overlap

    estimated_chunks = (
        1
        if total_frames <= chunk_size
        else 1 + max(1, (total_frames - chunk_size + step - 1) // step)
    )

    report_progress(
        4,
        f"Đang nạp mô hình AI ProPainter 3.0 ({device_label}{', FP16' if use_half else ''})...",
    )
    fix_raft, fix_flow_complete, model = load_propainter_models(propainter_dir, device, use_half)

    model_dtype = torch.float16 if use_half else torch.float32
    flow_mask_base = (
        torch.from_numpy(flow_mask_np)
        .to(device=device, dtype=model_dtype)
        .view(1, 1, 1, rh, rw)
    )
    mask_dilated_base = (
        torch.from_numpy(mask_dilated_np)
        .to(device=device, dtype=model_dtype)
        .view(1, 1, 1, rh, rw)
    )

    writer = StreamingVideoWriter(output_video_path, width, height, fps, hw_profile=hw_profile)
    enc_label = writer.encoder_label
    tier_tag = f"Hạng {hw_profile.tier} · " if hw_profile is not None else ""
    print(f"[ProPainter 3.0] Bộ mã hóa đầu ra: {enc_label}", flush=True)

    sil_info = mask_bundle["silhouette_info"]
    cov_tag = (
        f"mask viền {sil_info['coverage_pct']:.0f}%"
        if sil_info["silhouette_used"]
        else "mask hộp"
    )
    alpha_tag = " + khử Alpha" if sil_info["alpha_stats"]["active"] else ""
    report_progress(
        8,
        f"Đã nạp AI 3.0 ({tier_tag}{short_gpu} · {enc_label}) — ROI {rw}x{rh}px ({cov_tag}{alpha_tag})",
    )

    # Luồng nền giải mã trước (NVDEC cuvid khi có + đa luồng cắt ROI/khử Alpha) theo HardwareProfile
    chunk_queue = queue.Queue(maxsize=_chunk_queue_depth(chunk_size, width, height, hw_profile=hw_profile))
    reader_stop = threading.Event()
    reader_error = [None]
    tail_merge_threshold = overlap + 10

    def _chunk_reader_worker():
        try:
            frame_iter = iter_video_frames_rgb24(
                video_path, preferred_decoder=pref_dec, stop_event=reader_stop
            )
            lookahead = []
            stream_exhausted = False

            def pull_frames(count):
                nonlocal stream_exhausted
                pulled = []
                while len(pulled) < count and lookahead:
                    pulled.append(lookahead.pop(0))
                while len(pulled) < count and not stream_exhausted:
                    try:
                        pulled.append(next(frame_iter))
                    except StopIteration:
                        stream_exhausted = True
                        break
                return pulled

            def peek_has_more_than(threshold):
                nonlocal stream_exhausted
                while len(lookahead) <= threshold and not stream_exhausted:
                    try:
                        lookahead.append(next(frame_iter))
                    except StopIteration:
                        stream_exhausted = True
                        break
                return len(lookahead) > threshold

            carry_frames = []
            while not reader_stop.is_set():
                cur_frames = list(carry_frames)
                needed = chunk_size - len(cur_frames)
                if needed > 0:
                    cur_frames.extend(pull_frames(needed))

                if not cur_frames:
                    break

                has_more = peek_has_more_than(tail_merge_threshold)
                if not has_more and lookahead:
                    cur_frames.extend(lookahead)
                    lookahead.clear()

                if has_more:
                    carry_frames = cur_frames[max(0, len(cur_frames) - overlap) :]
                else:
                    carry_frames = []

                pre_cuts = detect_scene_cuts(cur_frames)
                pre_crops = _prepare_roi_crops(
                    cur_frames, roi_box, alpha_params, max_workers=cpu_workers
                )
                while not reader_stop.is_set():
                    try:
                        chunk_queue.put((cur_frames, has_more, pre_cuts, pre_crops), timeout=0.25)
                        break
                    except queue.Full:
                        continue

                if not has_more:
                    break
        except Exception as exc:
            reader_error[0] = exc
        finally:
            while True:
                try:
                    chunk_queue.put(None, timeout=0.25)
                    break
                except queue.Full:
                    if reader_stop.is_set():
                        break

    reader_thread = threading.Thread(
        target=_chunk_reader_worker, name="lunamedia-chunk-reader", daemon=True
    )
    reader_thread.start()

    processed_frames = 0
    chunk_index = 0
    total_scene_cuts = 0
    prev_overlap_rois = None
    t_infer_start = time.perf_counter()
    _PERF.reset()
    read_wait = 0.0

    try:
        while True:
            t_wait = time.perf_counter()
            item = chunk_queue.get()
            read_wait += time.perf_counter() - t_wait
            if item is None:
                if reader_error[0] is not None:
                    raise reader_error[0]
                break

            chunk_full_frames, has_more_chunks, scene_cuts, roi_crops = item
            chunk_index += 1
            cur_len = len(chunk_full_frames)
            display_total_chunks = (
                max(chunk_index, estimated_chunks) if has_more_chunks else chunk_index
            )

            if scene_cuts:
                new_cuts = [
                    c for c in scene_cuts if (prev_overlap_rois is None or c >= len(prev_overlap_rois))
                ]
                total_scene_cuts += len(new_cuts)

            shot_bounds = [0] + scene_cuts + [cur_len]
            chunk_commit_len = cur_len - overlap if has_more_chunks else cur_len
            end_frame_num = processed_frames + chunk_commit_len
            total_label = total_frames if total_frames > 0 else end_frame_num

            def on_chunk_subprogress(fraction):
                est_done = processed_frames + int(round(chunk_commit_len * fraction))
                if total_frames > 0:
                    est_done = min(total_frames, est_done)
                    pct = 8 + int(87 * est_done / max(1, total_frames))
                else:
                    pct = min(94, 8 + chunk_index * 5)
                elapsed = max(0.1, time.perf_counter() - t_infer_start)
                live_fps = est_done / elapsed
                fps_tag = f" · {live_fps:.0f} fps" if est_done >= 20 else ""
                report_progress(
                    pct,
                    f"Đang xử lý AI 3.0 ({tier_tag}{short_gpu} · {enc_label}{fps_tag}): "
                    f"Đoạn {chunk_index}/{display_total_chunks} — "
                    f"{min(end_frame_num, total_label)}/{total_label} khung hình",
                )

            on_chunk_subprogress(0.05)

            shots = [
                (shot_bounds[si], shot_bounds[si + 1])
                for si in range(len(shot_bounds) - 1)
                if shot_bounds[si + 1] > shot_bounds[si]
            ]
            inpainted_parts = []
            pref_gpu, pref_evt = (None, None)
            for si, (s_start, s_end) in enumerate(shots):
                sub_rois = roi_crops[s_start:s_end]
                cur_gpu, cur_evt = pref_gpu, pref_evt
                pref_gpu, pref_evt = (None, None)
                if cuda_ctx.enabled and si + 1 < len(shots):
                    ns, ne = shots[si + 1]
                    pref_gpu, pref_evt = cuda_ctx.prefetch_h2d(roi_crops[ns:ne])

                def on_subshot_progress(sub_frac, _start=s_start, _end=s_end):
                    overall_frac = (_start + (_end - _start) * sub_frac) / float(max(1, cur_len))
                    on_chunk_subprogress(overall_frac)

                part_out = _inpaint_with_oom_retry(
                    roi_frames_np=sub_rois,
                    flow_mask_base=flow_mask_base,
                    mask_dilated_base=mask_dilated_base,
                    fix_raft=fix_raft,
                    fix_flow_complete=fix_flow_complete,
                    model=model,
                    device=device,
                    use_half=use_half,
                    raft_iter=raft_iter,
                    neighbor_length=neighbor_length,
                    neighbor_stride=neighbor_stride,
                    ref_stride=ref_stride,
                    progress_callback=on_subshot_progress,
                    use_pinned_memory=use_pinned,
                    cuda_ctx=cuda_ctx,
                    prefetched_frames_gpu=cur_gpu,
                    prefetched_event=cur_evt,
                    enc_dec_batch_pixels=enc_dec_px,
                )
                inpainted_parts.append(part_out)

            inpainted_rois = (
                np.concatenate(inpainted_parts, axis=0)
                if len(inpainted_parts) > 1
                else inpainted_parts[0]
            )
            del roi_crops, inpainted_parts

            # Đẩy việc ghép ROI & mã hóa sang luồng nền để GPU lập tức xử lý chunk tiếp theo
            write_start = 0
            if prev_overlap_rois is not None:
                actual_overlap = min(len(prev_overlap_rois), cur_len)
                cut_in_overlap = [c for c in scene_cuts if 0 < c <= actual_overlap]
                first_overlap_cut = min(cut_in_overlap) if cut_in_overlap else actual_overlap
                for k in range(actual_overlap):
                    if k < first_overlap_cut:
                        weight = float(k + 1) / float(first_overlap_cut + 1)
                        blended_roi = (
                            (1.0 - weight) * prev_overlap_rois[k] + weight * inpainted_rois[k]
                        )
                    else:
                        blended_roi = inpainted_rois[k]
                    writer.write_composite_frame(
                        chunk_full_frames[k], blended_roi, roi_box, blend_alpha
                    )
                    processed_frames += 1
                write_start = actual_overlap
                prev_overlap_rois = None

            if has_more_chunks:
                write_end = max(write_start, cur_len - overlap)
                for k in range(write_start, write_end):
                    writer.write_composite_frame(
                        chunk_full_frames[k], inpainted_rois[k], roi_box, blend_alpha
                    )
                    processed_frames += 1

                tail_cuts = [c for c in scene_cuts if c >= write_end]
                if tail_cuts and tail_cuts[0] == write_end:
                    prev_overlap_rois = None
                else:
                    prev_overlap_rois = inpainted_rois[write_end:cur_len]
            else:
                for k in range(write_start, cur_len):
                    writer.write_composite_frame(
                        chunk_full_frames[k], inpainted_rois[k], roi_box, blend_alpha
                    )
                    processed_frames += 1
                break
    finally:
        reader_stop.set()
        while True:
            try:
                chunk_queue.get_nowait()
            except queue.Empty:
                break
        reader_thread.join(timeout=5.0)
        writer.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if processed_frames <= 0:
        raise RuntimeError(f"Không xử lý được khung hình nào từ video: {video_path}")

    avg_fps = processed_frames / max(0.1, time.perf_counter() - t_infer_start)
    print(_PERF.summary(read_wait=read_wait, write_wait=writer.put_wait_seconds), flush=True)
    print(
        f"[ProPainter 2.0] Shot-Aware Scene-Cut: phát hiện và cô lập {total_scene_cuts} điểm chuyển cảnh "
        f"qua {chunk_index} đoạn (trung bình {avg_fps:.1f} fps, bộ mã hóa {enc_label}).",
        flush=True,
    )
    report_progress(
        96,
        f"Đã xử lý xong {processed_frames} khung hình ({enc_label} · {avg_fps:.0f} fps); đang ghép âm thanh gốc...",
    )
    return output_video_path


def parse_compat_cli(argv):
    """Hỗ trợ cả lời gọi trực tiếp lẫn lời gọi cũ truyền kèm đường dẫn inference_propainter.py."""
    args_list = list(argv)
    propainter_dir = None
    if args_list and not args_list[0].startswith("-"):
        first_path = Path(args_list[0])
        if first_path.name == "inference_propainter.py" or first_path.suffix == ".py":
            propainter_dir = first_path.resolve().parent
            args_list = args_list[1:]

    parser = argparse.ArgumentParser(description="LunaMedia ProPainter 3.0 ROI + Dynamic Runner")
    parser.add_argument("-i", "--video", required=True, help="Đường dẫn tệp video đầu vào")
    parser.add_argument("-m", "--mask", help="Đường dẫn tệp mask nhị phân")
    parser.add_argument("-o", "--output", required=True, help="Đường dẫn tệp/thư mục đầu ra")
    parser.add_argument(
        "--mode",
        choices=["ai", "balanced", "fast"],
        default="ai",
        help="Chế độ xử lý: ai (ProPainter 3.0), balanced (Cân Bằng 3.5), hoặc fast (Siêu Tốc)",
    )
    parser.add_argument(
        "--perf_profile",
        choices=["auto", "eco", "max"],
        default="auto",
        help="Mức phân tải tài nguyên: auto, eco, hoặc max",
    )
    parser.add_argument(
        "--tracking",
        choices=["static", "dynamic"],
        default="static",
        help="Kiểu theo dõi: static (cố định) hoặc dynamic (chuyển động)",
    )
    parser.add_argument(
        "--ref_time",
        type=float,
        default=1.0,
        help="Mốc thời gian (giây) của khung hình mẫu cho tracking dynamic",
    )
    parser.add_argument(
        "--box",
        "-b",
        action="append",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="Tọa độ vùng watermark X Y W H (có thể lặp nhiều lần)",
    )
    parser.add_argument(
        "--time_range",
        action="append",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="Khoảng giây áp dụng tương ứng từng --box: START END (< 0 = không giới hạn)",
    )
    parser.add_argument("--subvideo_length", type=int, default=0, help="Độ dài mỗi đoạn xử lý")
    parser.add_argument("--overlap", type=int, default=-1, help="Số khung hình gối đầu giữa 2 đoạn")
    parser.add_argument("--neighbor_length", type=int, default=0)
    parser.add_argument("--neighbor_stride", type=int, default=0)
    parser.add_argument("--ref_stride", type=int, default=0)
    parser.add_argument("--mask_dilation", type=int, default=4)
    parser.add_argument("--raft_iter", type=int, default=0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--propainter_dir", help="Thư mục ProPainter dùng chung")
    parser.add_argument("--track_json", default=None, help="Đường dẫn tệp JSON tọa độ watermark theo thời gian")

    parsed, _ = parser.parse_known_args(args_list)
    if parsed.propainter_dir:
        propainter_dir = Path(parsed.propainter_dir).resolve()
    elif propainter_dir is None:
        propainter_dir = resolve_propainter_dir()

    return parsed, propainter_dir


def main():
    parsed, propainter_dir = parse_compat_cli(sys.argv[1:])
    output_target = Path(parsed.output).resolve()
    if output_target.suffix.lower() not in (".mp4", ".mkv", ".avi", ".mov"):
        output_target.mkdir(parents=True, exist_ok=True)
        output_video_path = output_target / "inpaint_out.mp4"
    else:
        output_video_path = output_target

    boxes = parsed.box
    primary_box = boxes[0] if boxes else None
    hw_profile = get_hardware_profile(perf_profile=parsed.perf_profile)
    log_hardware_profile(hw_profile)

    if parsed.mode == "fast":
        run_fast_contour_removal(
            video_path=parsed.video,
            output_video_path=output_video_path,
            box=primary_box,
            boxes=boxes,
            time_ranges=parsed.time_range,
            mask_path=parsed.mask,
            mask_dilation=parsed.mask_dilation,
            tracking=parsed.tracking,
            ref_time=parsed.ref_time,
            hw_profile=hw_profile,
            perf_profile=parsed.perf_profile,
            track_json=parsed.track_json,
        )
    elif parsed.mode == "balanced":
        from balanced_inpainter import run_balanced_hybrid_removal

        run_balanced_hybrid_removal(
            video_path=parsed.video,
            output_video_path=output_video_path,
            box=primary_box,
            boxes=boxes,
            time_ranges=parsed.time_range,
            mask_path=parsed.mask,
            tracking=parsed.tracking,
            ref_time=parsed.ref_time,
            hw_profile=hw_profile,
            perf_profile=parsed.perf_profile,
            track_json=parsed.track_json,
        )
    else:
        run_roi_chunked_inpainting(
            video_path=parsed.video,
            output_video_path=output_video_path,
            propainter_dir=propainter_dir,
            box=primary_box,
            boxes=boxes,
            time_ranges=parsed.time_range,
            mask_path=parsed.mask,
            chunk_size=parsed.subvideo_length if parsed.subvideo_length > 0 else None,
            overlap=parsed.overlap if parsed.overlap >= 0 else None,
            mask_dilation=parsed.mask_dilation,
            neighbor_length=parsed.neighbor_length if parsed.neighbor_length > 0 else None,
            neighbor_stride=parsed.neighbor_stride if parsed.neighbor_stride > 0 else None,
            ref_stride=parsed.ref_stride if parsed.ref_stride > 0 else None,
            raft_iter=parsed.raft_iter if parsed.raft_iter > 0 else None,
            use_fp16=True if parsed.fp16 else None,
            tracking=parsed.tracking,
            ref_time=parsed.ref_time,
            hw_profile=hw_profile,
            perf_profile=parsed.perf_profile,
            track_json=parsed.track_json,
        )
    report_progress(99, "Đã tạo xong video kết quả")


if __name__ == "__main__":
    try:
        main()
    except LunaMediaResourceError as exc:
        print(f"LỖI AI: {exc}", flush=True)
        sys.exit(2)
    except Exception as exc:
        print(f"LỖI AI: {exc}", flush=True)
        sys.exit(1)
