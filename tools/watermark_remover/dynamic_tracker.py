"""
Bộ theo dõi Watermark Động (Dynamic Watermark Tracker 3.0) cho LunaMedia:
- Dual-Feature Edge-NCC: Trích xuất đặc trưng bất biến độ sáng nền gồm Gradient Sobel (Gx, Gy)
  và High-Pass Luminance (L - GaussianBlur(L)) từ khung hình mẫu tại --ref_time, kết hợp tinh lọc
  mẫu đa khung hình (multi-frame template refinement) để triệt nhiễu nền.
- Theo dõi lai 1 lượt giải mã PyAV cho N hộp watermark cùng lúc:
  1. Tìm kiếm cục bộ ±48px (OpenCV TM_CCOEFF_NORMED) bắt logo đứng yên / trôi liên tục (<0.5ms/frame).
  2. Tái phát hiện toàn khung hình (PyTorch GPU FFT Edge-NCC ~1-1.5ms trên RTX 3050, tự động fallback
     0.5x OpenCV matchTemplate + tinh chỉnh cục bộ trên CPU) bắt logo nhảy góc (TikTok/Sora/CapCut).
  3. Phát hiện đoạn logo ẩn (present=False) + lọc trung vị 3 khung hình + làm mượt rung ±1px.
  4. Thu thập tối đa 32 patch đã căn chỉnh (aligned patches) phân bố đều thời gian để tái sử dụng
     Auto-Silhouette Mask + Inverse Alpha Pre-Clean cho cả watermark chuyển động.
- Phân đoạn quỹ đạo thông minh (segment_trajectory): skip / static / moving (micro-chunk Union ROI <= 352px).
"""

from dataclasses import dataclass
import ctypes
import json
import math
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np


FEATURE_WEIGHTS = np.array([0.40, 0.40, 0.20], dtype=np.float32)
FEATURE_PAD = 8
DEFAULT_RING_PAD = 24


def available_physical_memory():
    """Return free physical RAM in bytes on Windows, or None when unknown."""
    if os.name != "nt":
        return None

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
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
    except (AttributeError, OSError):
        return None
    return int(status.ullAvailPhys)


def compute_prefetch_frames(width, height, chunk_hint=0, ram_fraction=0.25, min_frames=16, max_frames=256):
    """
    Số khung hình RGB24 tối đa được giải mã trước vào RAM:
    tối đa ram_fraction RAM trống, không vượt max(2 * chunk_hint, 64) và max_frames.
    Không đọc được RAM trống thì dùng 32 khung hình.
    """
    frame_bytes = max(1, int(width) * int(height) * 3)
    upper = min(int(max_frames), max(64, 2 * int(chunk_hint or 0)))
    free_ram = available_physical_memory()
    if not free_ram:
        return max(int(min_frames), min(32, upper))
    by_ram = int(free_ram * float(ram_fraction) // frame_bytes)
    return max(int(min_frames), min(upper, by_ram))


_CUVID_DECODER_MAP = {
    "h264": "h264_cuvid",
    "hevc": "hevc_cuvid",
    "h265": "hevc_cuvid",
    "vp9": "vp9_cuvid",
    "av1": "av1_cuvid",
}


def iter_video_frames_rgb24(video_path, preferred_decoder="pyav_auto", stop_event=None, decoder_out=None):
    """
    Giải mã luồng khung hình RGB24 có hỗ trợ phần cứng NVDEC (h264_cuvid/hevc_cuvid qua FFmpeg pipe)
    khi preferred_decoder == 'cuvid'; tự động fallback êm về PyAV thread_type='AUTO' nếu luồng/pixel
    format không hỗ trợ hoặc driver lỗi (không mất khung hình, không crash).
    """
    video_path = str(video_path)
    want_cuvid = str(preferred_decoder or "").strip().lower() == "cuvid"

    if want_cuvid:
        cuvid_codec = None
        width = 0
        height = 0
        try:
            with av.open(video_path) as probe_c:
                pvs = next((s for s in probe_c.streams if s.type == "video"), None)
                if pvs is not None:
                    cname = (pvs.codec_context.name or "").lower()
                    cuvid_codec = _CUVID_DECODER_MAP.get(cname)
                    width = int(pvs.codec_context.width or 0)
                    height = int(pvs.codec_context.height or 0)
        except Exception:
            cuvid_codec = None

        if cuvid_codec and width > 0 and height > 0:
            frame_bytes = width * height * 3
            proc = None
            yielded_any = False
            try:
                cmd = [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-noautorotate",
                    "-hwaccel",
                    "cuda",
                    "-c:v",
                    cuvid_codec,
                    "-i",
                    video_path,
                    "-an",
                    "-sn",
                    "-dn",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=max(frame_bytes * 2, 1024 * 1024),
                )
                stdout = proc.stdout
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return
                    raw = stdout.read(frame_bytes)
                    if not raw or len(raw) < frame_bytes:
                        break
                    if not yielded_any:
                        yielded_any = True
                        if decoder_out is not None:
                            decoder_out[0] = "NVDEC"
                    yield np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()

                if yielded_any:
                    return
            except Exception:
                if yielded_any:
                    raise
            finally:
                if proc is not None:
                    try:
                        if proc.stdout is not None:
                            proc.stdout.close()
                    except OSError:
                        pass
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=2.0)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass

    if decoder_out is not None:
        decoder_out[0] = "PyAV"
    with av.open(video_path) as container:
        vs = next((s for s in container.streams if s.type == "video"), None)
        if vs is None:
            raise ValueError(f"Không tìm thấy luồng hình trong video: {video_path}")
        vs.thread_type = "AUTO"
        for frame in container.decode(vs):
            if stop_event is not None and stop_event.is_set():
                return
            yield frame.to_ndarray(format="rgb24")


class PrefetchFrameReader:
    """
    Luồng nền giải mã video (NVDEC cuvid hoặc PyAV AUTO) thành khung hình RGB24 vào hàng đợi giới hạn
    theo RAM, để luồng chính (GPU / tracking) không phải chờ giải mã.
    - pull(count): lấy tối đa count khung hình theo đúng thứ tự (ít hơn khi hết video).
    - push_front(items): trả khung hình về đầu hàng (giống lookahead cũ).
    - Duyệt `for frame in reader` lấy từng khung hình tới hết.
    - Lỗi giải mã trong luồng nền được ném lại ở luồng chính khi tới cuối hàng đợi.
    - wait_seconds: tổng thời gian luồng chính phải chờ khung hình (đo nút thắt giải mã).
    """

    _END = object()

    def __init__(
        self,
        video_path,
        max_buffer_frames=32,
        name="lunamedia-prefetch-reader",
        preferred_decoder="pyav_auto",
    ):
        self._video_path = str(video_path)
        self._preferred_decoder = preferred_decoder or "pyav_auto"
        self._decoder_used = ["PyAV"]
        self._queue = queue.Queue(maxsize=max(2, int(max_buffer_frames)))
        self._stop = threading.Event()
        self._error = None
        self._pushback = []
        self._finished = False
        self.wait_seconds = 0.0
        self._thread = threading.Thread(target=self._worker, name=name, daemon=True)
        self._thread.start()

    @property
    def decoder_label(self):
        return self._decoder_used[0]

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.25)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self):
        try:
            for rgb in iter_video_frames_rgb24(
                self._video_path,
                preferred_decoder=self._preferred_decoder,
                stop_event=self._stop,
                decoder_out=self._decoder_used,
            ):
                if self._stop.is_set():
                    return
                if not self._put(rgb):
                    return
        except Exception as exc:
            self._error = exc
        finally:
            self._put(self._END)

    def _next(self):
        if self._pushback:
            return self._pushback.pop(0)
        if self._finished:
            return None
        t0 = time.perf_counter()
        item = self._queue.get()
        self.wait_seconds += time.perf_counter() - t0
        if item is self._END:
            self._finished = True
            if self._error is not None:
                raise self._error
            return None
        return item

    def pull(self, count):
        out = []
        while len(out) < count:
            frame = self._next()
            if frame is None:
                break
            out.append(frame)
        return out

    def push_front(self, items):
        if items:
            self._pushback[0:0] = list(items)

    def __iter__(self):
        while True:
            frame = self._next()
            if frame is None:
                return
            yield frame

    def close(self):
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


@dataclass
class FrameTrack:
    x: int
    y: int
    w: int
    h: int
    present: bool
    score: float


@dataclass
class TrackSegment:
    kind: str  # "skip" | "static" | "moving"
    start: int
    end: int
    roi_box: tuple | None = None  # (rx, ry, rw, rh)
    static_pos: tuple | None = None  # (x, y) for static
    positions: list | None = None  # [(x, y), ...] for frames in [start, end)


@dataclass
class WatermarkTrackResult:
    box_index: int
    ref_box: tuple  # (bx, by, bw, bh)
    tracks: list
    aligned_samples: np.ndarray  # (N, bh + 2*ring_pad, bw + 2*ring_pad, 3) float32
    ring_pad: int
    present_frames: int
    jump_count: int
    moving_frames: int


def _clamp_box(box, width, height):
    bx, by, bw, bh = [int(v) for v in box]
    bx = max(0, min(width - 1, bx))
    by = max(0, min(height - 1, by))
    bw = max(8, min(width - bx, bw))
    bh = max(8, min(height - by, bh))
    if bx + bw > width:
        bx = max(0, width - bw)
    if by + bh > height:
        by = max(0, height - bh)
    return (bx, by, bw, bh)


def _compute_features_cpu(rgb_patch):
    """Trích xuất bộ đặc trưng kép (Gx, Gy, L_hp) shape (3, H, W) float32 từ patch RGB uint8."""
    gray = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    blur = cv2.GaussianBlur(gray, (9, 9), sigmaX=2.0, borderType=cv2.BORDER_REFLECT_101)
    l_hp = gray - blur
    return np.stack([gx, gy, l_hp], axis=0)


def _crop_padded_rgb(frame_rgb, x0, y0, x1, y1):
    """Cắt vùng [y0:y1, x0:x1] có bù biên phản xạ an toàn nếu vượt mép khung hình."""
    h, w = frame_rgb.shape[:2]
    vx0 = max(0, x0)
    vy0 = max(0, y0)
    vx1 = min(w, x1)
    vy1 = min(h, y1)

    if vx1 <= vx0 or vy1 <= vy0:
        return np.zeros((max(1, y1 - y0), max(1, x1 - x0), 3), dtype=np.uint8)

    patch = frame_rgb[vy0:vy1, vx0:vx1]
    pad_l = vx0 - x0
    pad_t = vy0 - y0
    pad_r = x1 - vx1
    pad_b = y1 - vy1
    if pad_l == 0 and pad_t == 0 and pad_r == 0 and pad_b == 0:
        return patch

    border_mode = (
        cv2.BORDER_REFLECT_101
        if (patch.shape[0] >= 2 and patch.shape[1] >= 2)
        else cv2.BORDER_REPLICATE
    )
    return cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, border_mode)


def _extract_box_features_from_frame(frame_rgb, x, y, bw, bh):
    """Trích xuất (Gx, Gy, L_hp) cho ô (x, y, bw, bh) sau khi đệm biên để giữ nguyên cạnh viền."""
    pad = FEATURE_PAD
    padded = _crop_padded_rgb(frame_rgb, x - pad, y - pad, x + bw + pad, y + bh + pad)
    feats = _compute_features_cpu(padded)
    return feats[:, pad : pad + bh, pad : pad + bw].copy()


def _prepare_template(feat_3hw):
    """Chuẩn hóa mẫu 3 kênh zero-mean + tính trọng số kênh thích ứng."""
    feat = feat_3hw.astype(np.float32, copy=True)
    zm = np.empty_like(feat)
    norms = np.zeros(3, dtype=np.float32)
    weights = FEATURE_WEIGHTS.copy()
    area = float(max(1, feat.shape[1] * feat.shape[2]))

    for c in range(3):
        ch = feat[c]
        ch_zm = ch - float(np.mean(ch))
        norm = float(np.sqrt(np.sum(ch_zm * ch_zm)))
        std = norm / math.sqrt(area)
        zm[c] = ch_zm
        norms[c] = norm
        if std < 0.5:
            weights[c] = 0.0

    w_sum = float(np.sum(weights))
    if w_sum <= 1e-6:
        weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
    else:
        weights /= w_sum

    return {
        "raw": feat,
        "zm": zm,
        "norms": norms,
        "weights": weights,
        "w": int(feat.shape[2]),
        "h": int(feat.shape[1]),
    }


def extract_template_features(frame_rgb, box):
    """API công khai: trích xuất bộ đặc trưng mẫu kép (Gx, Gy, L_hp) từ 1 khung hình mẫu."""
    h, w = frame_rgb.shape[:2]
    bx, by, bw, bh = _clamp_box(box, w, h)
    feats = _extract_box_features_from_frame(frame_rgb, bx, by, bw, bh)
    return _prepare_template(feats)


def _match_local_cpu(frame_rgb, tmpl, cx, cy, search_radius=48):
    """
    Tìm kiếm cục bộ ±search_radius quanh (cx, cy) trên miền (Gx, Gy, L_hp) bằng OpenCV TM_CCOEFF_NORMED.
    Trả về (best_x, best_y, best_score).
    """
    frame_h, frame_w = frame_rgb.shape[:2]
    bw = tmpl["w"]
    bh = tmpl["h"]

    # Vùng tìm kiếm hợp lệ cho góc trên-trái (x, y)
    x_min = max(0, int(cx) - search_radius)
    y_min = max(0, int(cy) - search_radius)
    x_max = min(frame_w - bw, int(cx) + search_radius)
    y_max = min(frame_h - bh, int(cy) + search_radius)

    if x_max < x_min:
        x_min = max(0, min(frame_w - bw, int(cx)))
        x_max = x_min
    if y_max < y_min:
        y_min = max(0, min(frame_h - bh, int(cy)))
        y_max = y_min

    # Vùng ảnh cần trích xuất đặc trưng (kèm đệm biên FEATURE_PAD)
    pad = FEATURE_PAD
    rx0 = x_min
    ry0 = y_min
    rx1 = x_max + bw
    ry1 = y_max + bh

    padded = _crop_padded_rgb(frame_rgb, rx0 - pad, ry0 - pad, rx1 + pad, ry1 + pad)
    feats = _compute_features_cpu(padded)[:, pad : pad + (ry1 - ry0), pad : pad + (rx1 - rx0)]

    out_h = (ry1 - ry0) - bh + 1
    out_w = (rx1 - rx0) - bw + 1
    if out_h <= 0 or out_w <= 0:
        return (x_min, y_min, 0.0)

    weights = tmpl["weights"]
    zm = tmpl["zm"]
    score_map = np.zeros((out_h, out_w), dtype=np.float32)

    for c in range(3):
        w_c = float(weights[c])
        if w_c <= 0.0:
            continue
        res = cv2.matchTemplate(feats[c], zm[c], cv2.TM_CCOEFF_NORMED)
        score_map += w_c * res

    _, max_val, _, max_loc = cv2.minMaxLoc(score_map)
    best_x = rx0 + int(max_loc[0])
    best_y = ry0 + int(max_loc[1])
    score = float(max_val)
    if not math.isfinite(score):
        score = 0.0

    # Chống đỉnh giả trên vùng nền đen phẳng nhiễu nhỏ
    if score > 0.25:
        peak_patch = feats[:, best_y - ry0 : best_y - ry0 + bh, best_x - rx0 : best_x - rx0 + bw]
        peak_energy = float(np.mean(np.var(peak_patch, axis=(1, 2))))
        if peak_energy < 1.5:
            score *= peak_energy / 1.5

    return (best_x, best_y, score)


def _match_global_cpu(frame_rgb, tmpl):
    """Fallback CPU: quét toàn khung hình ở tỷ lệ 0.5x (nếu hộp đủ lớn) rồi tinh chỉnh cục bộ ±10px ở 1.0x."""
    frame_h, frame_w = frame_rgb.shape[:2]
    bw = tmpl["w"]
    bh = tmpl["h"]

    use_half = (bw >= 24 and bh >= 24 and frame_w >= 320 and frame_h >= 240)
    if use_half:
        small_w = max(bw // 2 + 2, frame_w // 2)
        small_h = max(bh // 2 + 2, frame_h // 2)
        small_rgb = cv2.resize(frame_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small_feats = _compute_features_cpu(small_rgb)
        tw_s = max(6, bw // 2)
        th_s = max(6, bh // 2)

        out_h = small_h - th_s + 1
        out_w = small_w - tw_s + 1
        if out_h > 0 and out_w > 0:
            score_map = np.zeros((out_h, out_w), dtype=np.float32)
            weights = tmpl["weights"]
            zm = tmpl["zm"]
            for c in range(3):
                w_c = float(weights[c])
                if w_c <= 0.0:
                    continue
                t_small = cv2.resize(zm[c], (tw_s, th_s), interpolation=cv2.INTER_AREA)
                t_small -= float(np.mean(t_small))
                res = cv2.matchTemplate(small_feats[c], t_small, cv2.TM_CCOEFF_NORMED)
                score_map += w_c * res

            # Lấy top-3 ứng viên cách nhau ít nhất nửa kích thước hộp rồi tinh chỉnh full-res
            candidates = []
            work_map = score_map.copy()
            suppress_x = max(4, tw_s // 2)
            suppress_y = max(4, th_s // 2)
            for _ in range(3):
                _, mv, _, ml = cv2.minMaxLoc(work_map)
                if not math.isfinite(mv) or mv < 0.15:
                    break
                cx = min(frame_w - bw, max(0, int(ml[0]) * 2))
                cy = min(frame_h - bh, max(0, int(ml[1]) * 2))
                candidates.append((cx, cy))
                y0 = max(0, ml[1] - suppress_y)
                y1 = min(out_h, ml[1] + suppress_y + 1)
                x0 = max(0, ml[0] - suppress_x)
                x1 = min(out_w, ml[0] + suppress_x + 1)
                work_map[y0:y1, x0:x1] = -1.0

            best = (0, 0, 0.0)
            for cx, cy in candidates:
                rx, ry, sc = _match_local_cpu(frame_rgb, tmpl, cx, cy, search_radius=12)
                if sc > best[2]:
                    best = (rx, ry, sc)
            return best

    # Full-res CPU matchTemplate cho hộp rất nhỏ
    feats = _compute_features_cpu(frame_rgb)
    out_h = frame_h - bh + 1
    out_w = frame_w - bw + 1
    if out_h <= 0 or out_w <= 0:
        return (0, 0, 0.0)
    score_map = np.zeros((out_h, out_w), dtype=np.float32)
    for c in range(3):
        w_c = float(tmpl["weights"][c])
        if w_c <= 0.0:
            continue
        score_map += w_c * cv2.matchTemplate(feats[c], tmpl["zm"][c], cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(score_map)
    score = float(max_val) if math.isfinite(max_val) else 0.0
    return (int(max_loc[0]), int(max_loc[1]), score)


class _GpuGlobalEdgeMatcher:
    """
    Bộ quét toàn khung hình Edge-NCC bằng PyTorch GPU FFT (RTX 3050: ~1.0-1.5ms/khung hình 1280x720):
    - Tính (Gx, Gy, L_hp) trực tiếp trên GPU với kernel giống hệt OpenCV Sobel 3x3 + Gaussian 9x9.
    - Tính cross-correlation toàn khung hình độ phân giải 1x bằng torch.fft.rfft2/irfft2 (O(HW log HW),
      tốc độ bất biến theo kích thước hộp watermark).
    - Tính phương sai cục bộ bằng integral image (cumsum float64 trên GPU) chống suy giảm độ chính xác.
    """

    def __init__(self, frame_h, frame_w, templates, device):
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.device = device
        self.frame_h = int(frame_h)
        self.frame_w = int(frame_w)

        # Kernel Sobel 3x3 giống OpenCV
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ).view(1, 1, 3, 3)
        ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ).view(1, 1, 3, 3)
        self.sobel_xy = torch.cat([kx, ky], dim=0)  # (2, 1, 3, 3)

        # Kernel Gaussian 1D tách được 9-tap sigma=2.0 giống cv2.GaussianBlur(..., (9, 9), 2.0)
        g1d = cv2.getGaussianKernel(9, 2.0).astype(np.float32).reshape(-1)
        self.gauss_x = torch.from_numpy(g1d).to(device).view(1, 1, 1, 9)
        self.gauss_y = torch.from_numpy(g1d).to(device).view(1, 1, 9, 1)

        self.luma_w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=device).view(
            1, 3, 1, 1
        )

        # Tiền tính FFT liên hợp cho từng mẫu watermark
        self.tmpl_gpu = []
        for tmpl in templates:
            bh, bw = tmpl["h"], tmpl["w"]
            zm = torch.from_numpy(tmpl["zm"]).to(device=device, dtype=torch.float32)  # (3, bh, bw)
            pad_t = torch.zeros((3, self.frame_h, self.frame_w), dtype=torch.float32, device=device)
            pad_t[:, :bh, :bw] = zm
            t_fft_conj = torch.conj(torch.fft.rfft2(pad_t))
            norms = torch.from_numpy(tmpl["norms"]).to(device=device, dtype=torch.float32).view(3, 1, 1)
            weights = (
                torch.from_numpy(tmpl["weights"]).to(device=device, dtype=torch.float32).view(3, 1, 1)
            )
            self.tmpl_gpu.append(
                {
                    "bh": bh,
                    "bw": bw,
                    "t_fft_conj": t_fft_conj,
                    "norms": norms,
                    "weights": weights,
                    "area": float(bw * bh),
                }
            )

        self._cached_frame_id = None
        self._cached_state = None

    def _prepare_frame(self, frame_rgb, frame_id):
        if self._cached_frame_id == frame_id and self._cached_state is not None:
            return self._cached_state

        torch = self.torch
        F = self.F
        with torch.inference_mode():
            rgb_t = (
                torch.from_numpy(frame_rgb)
                .to(device=self.device, dtype=torch.float32, non_blocking=True)
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            gray = (rgb_t * self.luma_w).sum(dim=1, keepdim=True)  # (1, 1, H, W)
            g_sob_pad = F.pad(gray, (1, 1, 1, 1), mode="reflect")
            sobel = F.conv2d(g_sob_pad, self.sobel_xy)  # (1, 2, H, W)

            g_blur = F.conv2d(F.pad(gray, (4, 4, 0, 0), mode="reflect"), self.gauss_x)
            g_blur = F.conv2d(F.pad(g_blur, (0, 0, 4, 4), mode="reflect"), self.gauss_y)
            l_hp = gray - g_blur

            feats = torch.cat([sobel, l_hp], dim=1)[0]  # (3, H, W)
            # Căn giữa toàn cục trước khi tính tích phân để tối ưu độ chính xác số thực
            feats_c = feats - feats.mean(dim=(-2, -1), keepdim=True)
            i_fft = torch.fft.rfft2(feats_c)

            feats_f64 = feats_c.double()
            p1 = F.pad(feats_f64.cumsum(dim=-2).cumsum(dim=-1), (1, 0, 1, 0))
            p2 = F.pad((feats_f64 * feats_f64).cumsum(dim=-2).cumsum(dim=-1), (1, 0, 1, 0))

            self._cached_frame_id = frame_id
            self._cached_state = (i_fft, p1, p2)
            return self._cached_state

    def match(self, frame_rgb, frame_id, box_idx):
        torch = self.torch
        entry = self.tmpl_gpu[box_idx]
        bh = entry["bh"]
        bw = entry["bw"]
        out_h = self.frame_h - bh + 1
        out_w = self.frame_w - bw + 1
        if out_h <= 0 or out_w <= 0:
            return (0, 0, 0.0)

        with torch.inference_mode():
            i_fft, p1, p2 = self._prepare_frame(frame_rgb, frame_id)
            corr = torch.fft.irfft2(i_fft * entry["t_fft_conj"], s=(self.frame_h, self.frame_w))
            corr = corr[:, :out_h, :out_w]

            s1 = p1[:, bh:, bw:] - p1[:, :-bh, bw:] - p1[:, bh:, :-bw] + p1[:, :-bh, :-bw]
            s2 = p2[:, bh:, bw:] - p2[:, :-bh, bw:] - p2[:, bh:, :-bw] + p2[:, :-bh, :-bw]
            area = entry["area"]
            var_i = (s2 - (s1 * s1) / area).clamp(min=0.0).float()

            # Đệm nhiễu nhỏ để nền đen phẳng không tạo đỉnh giả
            eps_var = area * 2.0
            denom = torch.sqrt(var_i + eps_var) * entry["norms"].clamp(min=1e-6)
            ncc = (corr / denom).clamp(-1.0, 1.0)
            score_map = (ncc * entry["weights"]).sum(dim=0)

            flat_idx = int(torch.argmax(score_map).item())
            best_score = float(score_map.view(-1)[flat_idx].item())
            best_y = flat_idx // out_w
            best_x = flat_idx % out_w
            if not math.isfinite(best_score):
                best_score = 0.0
            return (best_x, best_y, best_score)


def _load_reference_window(video_path, ref_time_sec, half_window=12):
    """
    Đọc khung hình mẫu tại ref_time_sec cùng cửa sổ ±half_window khung hình lân cận
    để trích xuất và tinh lọc mẫu đa khung hình.
    Trả về (ref_frame_rgb, neighbor_frames_rgb, ref_pts_sec, width, height, fps, est_frames).
    """
    with av.open(str(video_path)) as container:
        vs = next((s for s in container.streams if s.type == "video"), None)
        if vs is None:
            raise ValueError(f"Không tìm thấy luồng hình trong video: {video_path}")
        vs.thread_type = "AUTO"

        rate = vs.average_rate or vs.base_rate or vs.guessed_rate
        fps = float(rate) if rate and float(rate) > 0 else 30.0
        width = int(vs.codec_context.width or 0)
        height = int(vs.codec_context.height or 0)

        duration_sec = 0.0
        if vs.duration and vs.time_base:
            duration_sec = float(vs.duration * vs.time_base)
        elif container.duration:
            duration_sec = float(container.duration) / float(av.time_base)

        est_frames = int(vs.frames or 0)
        if est_frames <= 0 and duration_sec > 0:
            est_frames = int(round(duration_sec * fps))

        clamped_ref = max(0.0, float(ref_time_sec))
        if duration_sec > 0.05:
            clamped_ref = min(clamped_ref, max(0.0, duration_sec - 0.05))

        win_margin_sec = (half_window + 4) / max(1.0, fps)
        seek_t = max(0.0, clamped_ref - win_margin_sec)
        end_t = clamped_ref + win_margin_sec

        if seek_t > 0.0 and vs.time_base:
            try:
                container.seek(int(seek_t / float(vs.time_base)), stream=vs, backward=True, any_frame=False)
            except av.AVError:
                pass

        decoded = []
        frame_counter = 0
        tb = float(vs.time_base) if vs.time_base else (1.0 / fps)
        for frame in container.decode(vs):
            if frame.pts is not None:
                t_sec = float(frame.pts * tb)
            else:
                t_sec = seek_t + frame_counter / fps
            frame_counter += 1

            if t_sec < clamped_ref - win_margin_sec - 0.5:
                continue
            decoded.append((t_sec, frame.to_ndarray(format="rgb24")))
            if t_sec >= end_t and len(decoded) >= 2 * half_window + 1:
                break
            if len(decoded) >= 180:
                break

        if not decoded:
            try:
                container.seek(0)
            except av.AVError:
                pass
            for idx, frame in enumerate(container.decode(vs)):
                decoded.append((idx / fps, frame.to_ndarray(format="rgb24")))
                if len(decoded) >= 2 * half_window + 1:
                    break

        if not decoded:
            raise RuntimeError(f"Không giải mã được khung hình mẫu từ video: {video_path}")

        best_i = min(range(len(decoded)), key=lambda i: abs(decoded[i][0] - clamped_ref))
        ref_t, ref_rgb = decoded[best_i]
        if width <= 0 or height <= 0:
            height, width = ref_rgb.shape[:2]

        lo = max(0, best_i - half_window)
        hi = min(len(decoded), best_i + half_window + 1)
        neighbors = [decoded[i][1] for i in range(lo, hi)]
        ref_local_idx = best_i - lo
        return ref_rgb, neighbors, ref_local_idx, ref_t, width, height, fps, est_frames


def _build_refined_template(ref_rgb, neighbors, ref_local_idx, box):
    """
    Xây dựng mẫu Edge-NCC từ khung hình mẫu và tinh lọc đa khung hình (multi-frame refinement):
    - Quét tiến và lùi từ ref_local_idx trong cửa sổ ±12 khung hình.
    - Nếu logo đứng yên (±2px) hoặc di chuyển mượt với độ khớp cao (>= 0.58), căn chỉnh các bản đồ
      (Gx, Gy, L_hp) về cùng gốc và lấy trung vị để loại bỏ nền động phía sau logo.
    """
    h, w = ref_rgb.shape[:2]
    bx, by, bw, bh = _clamp_box(box, w, h)
    base_feats = _extract_box_features_from_frame(ref_rgb, bx, by, bw, bh)
    base_tmpl = _prepare_template(base_feats)

    aligned_feats = [base_feats]
    n = len(neighbors)

    # Quét tiến
    cur_x, cur_y = bx, by
    for i in range(ref_local_idx + 1, n):
        nx, ny, sc = _match_local_cpu(neighbors[i], base_tmpl, cur_x, cur_y, search_radius=16)
        if sc >= 0.58 and (abs(nx - cur_x) <= 12 and abs(ny - cur_y) <= 12):
            aligned_feats.append(_extract_box_features_from_frame(neighbors[i], nx, ny, bw, bh))
            cur_x, cur_y = nx, ny
        else:
            break

    # Quét lùi
    cur_x, cur_y = bx, by
    for i in range(ref_local_idx - 1, -1, -1):
        nx, ny, sc = _match_local_cpu(neighbors[i], base_tmpl, cur_x, cur_y, search_radius=16)
        if sc >= 0.58 and (abs(nx - cur_x) <= 12 and abs(ny - cur_y) <= 12):
            aligned_feats.append(_extract_box_features_from_frame(neighbors[i], nx, ny, bw, bh))
            cur_x, cur_y = nx, ny
        else:
            break

    if len(aligned_feats) >= 5:
        med_feats = np.median(np.stack(aligned_feats, axis=0), axis=0).astype(np.float32)
        refined_tmpl = _prepare_template(med_feats)
        # Xác minh mẫu tinh lọc vẫn khớp rất tốt trên chính khung hình mẫu
        _, _, sanity = _match_local_cpu(ref_rgb, refined_tmpl, bx, by, search_radius=2)
        if sanity >= 0.55:
            return refined_tmpl

    return base_tmpl


def _postprocess_tracks(tracks, width, height):
    """
    Hậu xử lý quỹ đạo:
    1. Lọc trung vị 3 khung hình trên cờ present (khử đứt quãng 1 frame hoặc báo nhầm 1 frame).
    2. Làm mượt rung ±1px trên đoạn đứng yên (snap về trung vị tọa độ) và lọc trung vị 3 khung hình
       nhẹ trên đoạn trôi liên tục (không bao giờ lọc xuyên qua bước nhảy > 24px).
    """
    n = len(tracks)
    if n == 0:
        return tracks

    # 1. Lọc trung vị 3 khung hình trên present
    if n >= 3:
        orig_present = [t.present for t in tracks]
        for i in range(1, n - 1):
            votes = int(orig_present[i - 1]) + int(orig_present[i]) + int(orig_present[i + 1])
            new_p = votes >= 2
            if new_p and not tracks[i].present:
                # Lấp lỗ hổng 1 khung hình nếu hai bên không nhảy góc xa
                prev_t = tracks[i - 1]
                next_t = tracks[i + 1]
                if abs(prev_t.x - next_t.x) <= 32 and abs(prev_t.y - next_t.y) <= 32:
                    tracks[i].x = int(round(0.5 * (prev_t.x + next_t.x)))
                    tracks[i].y = int(round(0.5 * (prev_t.y + next_t.y)))
                    tracks[i].present = True
            elif not new_p and tracks[i].present:
                tracks[i].present = False

    # 2. Tìm các đoạn liên tục không nhảy góc và làm mượt rung ±1px
    i = 0
    while i < n:
        if not tracks[i].present:
            i += 1
            continue
        j = i + 1
        while j < n and tracks[j].present:
            if abs(tracks[j].x - tracks[j - 1].x) > 32 or abs(tracks[j].y - tracks[j - 1].y) > 32:
                break
            j += 1

        # Đoạn liên tục [i, j)
        run_len = j - i
        if run_len >= 3:
            xs = np.array([tracks[k].x for k in range(i, j)], dtype=np.int32)
            ys = np.array([tracks[k].y for k in range(i, j)], dtype=np.int32)

            # Lọc trung vị 3 khung hình khử nhiễu 1px
            xs_med = xs.copy()
            ys_med = ys.copy()
            for k in range(1, run_len - 1):
                xs_med[k] = int(np.median(xs[k - 1 : k + 2]))
                ys_med[k] = int(np.median(ys[k - 1 : k + 2]))
            xs, ys = xs_med, ys_med

            # Khóa cứng các phân đoạn đứng yên (±2px) về tọa độ trung vị
            s = 0
            while s < run_len:
                e = s + 1
                min_x = max_x = int(xs[s])
                min_y = max_y = int(ys[s])
                while e < run_len:
                    nmin_x = min(min_x, int(xs[e]))
                    nmax_x = max(max_x, int(xs[e]))
                    nmin_y = min(min_y, int(ys[e]))
                    nmax_y = max(max_y, int(ys[e]))
                    if (nmax_x - nmin_x) <= 3 and (nmax_y - nmin_y) <= 3:
                        min_x, max_x, min_y, max_y = nmin_x, nmax_x, nmin_y, nmax_y
                        e += 1
                    else:
                        break
                if (e - s) >= 4 or (s == 0 and e == run_len):
                    mx = int(round(float(np.median(xs[s:e]))))
                    my = int(round(float(np.median(ys[s:e]))))
                    xs[s:e] = mx
                    ys[s:e] = my
                s = e

            for idx_rel in range(run_len):
                tr = tracks[i + idx_rel]
                tr.x = max(0, min(width - tr.w, int(xs[idx_rel])))
                tr.y = max(0, min(height - tr.h, int(ys[idx_rel])))
        i = j

    return tracks


def _collect_aligned_sample_store(num_bins=32):
    return {
        "bins": [None] * num_bins,  # mỗi bin giữ (score, frame_idx, patch_u8)
        "fallback": [],  # danh sách (frame_idx, score, patch_u8) khi logo chỉ xuất hiện ở đoạn ngắn
        "fallback_stride": 1,
        "seen_present": 0,
    }


def _record_aligned_sample(
    store,
    frame_rgb,
    x,
    y,
    bw,
    bh,
    score,
    frame_idx,
    est_total,
    ring_pad,
    range_start=0,
    range_span=None,
):
    if score < 0.42:
        return
    num_bins = len(store["bins"])
    span = int(range_span) if (range_span is not None and range_span > 0) else max(1, est_total)
    rel_idx = max(0, int(frame_idx) - int(range_start))
    bin_idx = min(num_bins - 1, int((rel_idx * num_bins) / max(1, span)))
    cur = store["bins"][bin_idx]
    need_bin = (cur is None) or (score > cur[0] + 0.02)

    store["seen_present"] += 1
    need_fb = (store["seen_present"] % store["fallback_stride"] == 0)

    if not need_bin and not need_fb:
        return

    patch = _crop_padded_rgb(
        frame_rgb, x - ring_pad, y - ring_pad, x + bw + ring_pad, y + bh + ring_pad
    ).copy()

    if need_bin:
        store["bins"][bin_idx] = (float(score), int(frame_idx), patch)

    if need_fb:
        store["fallback"].append((int(frame_idx), float(score), patch))
        if len(store["fallback"]) > 64:
            store["fallback"] = store["fallback"][::2]
            store["fallback_stride"] *= 2


def _finalize_aligned_samples(store, bw, bh, ring_pad, max_samples=32):
    bin_entries = [b for b in store["bins"] if b is not None]
    if len(bin_entries) >= 16:
        bin_entries.sort(key=lambda item: item[1])
        chosen = [item[2] for item in bin_entries[:max_samples]]
    else:
        by_frame = {}
        for sc, fi, patch in bin_entries:
            by_frame[fi] = (sc, patch)
        for fi, sc, patch in store["fallback"]:
            if fi not in by_frame or sc > by_frame[fi][0]:
                by_frame[fi] = (sc, patch)
        sorted_frames = sorted(by_frame.keys())
        if len(sorted_frames) > max_samples:
            idxs = np.linspace(0, len(sorted_frames) - 1, max_samples, dtype=int)
            sorted_frames = [sorted_frames[idx] for idx in idxs]
        chosen = [by_frame[fi][1] for fi in sorted_frames]

    if not chosen:
        return np.empty((0, bh + 2 * ring_pad, bw + 2 * ring_pad, 3), dtype=np.float32)
    return np.stack(chosen, axis=0).astype(np.float32)


def track_watermarks_across_video(
    video_path,
    ref_time_sec,
    boxes,
    device=None,
    progress_cb=None,
    ring_pad=DEFAULT_RING_PAD,
    local_thresh=0.42,
    global_lock_thresh=0.48,
    hide_thresh=0.34,
    local_radius=48,
    time_ranges=None,
    preferred_decoder="pyav_auto",
    prefetch_frames=None,
):
    """
    Theo dõi đồng thời 1 hoặc nhiều hộp watermark trong DUY NHẤT 1 lượt giải mã PyAV:
    - Trích xuất & tinh lọc mẫu Dual-Feature Edge-NCC quanh ref_time_sec (nếu vùng i có khoảng khung
      [start_frame, end_frame] không chứa ref_time_sec, tự chọn khung tham chiếu hợp lệ trong khoảng đó).
    - Quét từng khung hình: bỏ qua (present=False) ngoài [start_frame, end_frame] của vùng i; trong khoảng
      dùng tìm cục bộ ±48px -> nếu rơi dưới 0.42 thì quét toàn khung hình GPU FFT (hoặc CPU 0.5x).
    - Thu thập tối đa 32 patch đã căn chỉnh cho mỗi hộp để chạy Auto-Silhouette + Inverse Alpha.
    Trả về danh sách WatermarkTrackResult tương ứng với từng hộp trong boxes.
    """
    video_path = Path(video_path).resolve()
    if not boxes:
        raise ValueError("Cần ít nhất 1 vùng watermark để theo dõi.")

    ref_rgb, neighbors, ref_local_idx, ref_t, width, height, fps, est_frames = _load_reference_window(
        video_path, ref_time_sec, half_window=12
    )
    clamped_boxes = [_clamp_box(b, width, height) for b in boxes]
    num_boxes = len(clamped_boxes)

    # Chuẩn hóa time_ranges [(start_frame, end_frame), ...] theo từng hộp (inclusive; end_frame=None = tới hết)
    norm_ranges = []
    for k in range(num_boxes):
        if time_ranges is not None and k < len(time_ranges) and time_ranges[k] is not None:
            sf, ef = time_ranges[k]
            sf = 0 if sf is None else max(0, int(sf))
            ef = None if ef is None else int(ef)
            norm_ranges.append((sf, ef))
        else:
            norm_ranges.append((0, None))

    ref_frame_est = int(round(max(0.0, float(ref_t)) * max(1.0, fps)))
    default_window = (ref_rgb, neighbors, ref_local_idx)
    extra_ref_cache = {}
    templates = []

    for k, box in enumerate(clamped_boxes):
        sf, ef = norm_ranges[k]
        in_range = (ref_frame_est >= sf) and (ef is None or ref_frame_est <= ef)
        if in_range or (ef is not None and ef < sf):
            w_rgb, w_neigh, w_idx = default_window
        else:
            # Tự chọn khung tham chiếu nằm bên trong [sf, ef] (ưu tiên giữa khoảng hợp lệ)
            if ef is not None:
                chosen_f = sf + max(0, (ef - sf) // 2)
            else:
                max_f = max(sf, est_frames - 1) if est_frames > 0 else sf + 15
                chosen_f = min(max_f, sf + min(15, max(0, (max_f - sf) // 2)))
            chosen_t = chosen_f / max(1.0, fps)
            cache_key = round(chosen_t, 2)
            if cache_key not in extra_ref_cache:
                ex_rgb, ex_neigh, ex_idx, _, _, _, _, _ = _load_reference_window(
                    video_path, chosen_t, half_window=12
                )
                extra_ref_cache[cache_key] = (ex_rgb, ex_neigh, ex_idx)
            w_rgb, w_neigh, w_idx = extra_ref_cache[cache_key]

        templates.append(_build_refined_template(w_rgb, w_neigh, w_idx, box))

    del ref_rgb, neighbors, default_window, extra_ref_cache

    # Khởi tạo bộ quét toàn khung hình GPU FFT nếu có CUDA
    gpu_matcher = None
    use_gpu = False
    try:
        import torch

        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
        if device is not None and getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
            gpu_matcher = _GpuGlobalEdgeMatcher(height, width, templates, device)
            use_gpu = True
    except Exception:
        gpu_matcher = None
        use_gpu = False

    tracks_per_box = [[] for _ in range(num_boxes)]
    sample_stores = [_collect_aligned_sample_store(num_bins=32) for _ in range(num_boxes)]

    # Trạng thái theo dõi từng hộp
    states = [
        {
            "prev_x": clamped_boxes[k][0],
            "prev_y": clamped_boxes[k][1],
            "prev_present": False,
            "cand_x": clamped_boxes[k][0],
            "cand_y": clamped_boxes[k][1],
            "cand_streak": 0,
            "cand_frame": -1,
            "initialized": False,
        }
        for k in range(num_boxes)
    ]

    est_total = max(1, est_frames)
    report_step = max(15, est_total // 40)
    frame_idx = 0

    # Giải mã trên luồng nền (hỗ trợ NVDEC cuvid khi có) để bước so khớp (CPU/GPU) không phải chờ decoder
    buf_frames = (
        int(prefetch_frames)
        if (prefetch_frames is not None and int(prefetch_frames) >= 8)
        else compute_prefetch_frames(width, height, chunk_hint=32, max_frames=64)
    )
    with PrefetchFrameReader(
        video_path,
        max_buffer_frames=buf_frames,
        name="lunamedia-tracker-reader",
        preferred_decoder=preferred_decoder,
    ) as reader:
        for rgb in reader:
            for k in range(num_boxes):
                bx, by, bw, bh = clamped_boxes[k]
                tmpl = templates[k]
                st = states[k]
                sf, ef = norm_ranges[k]

                # Bỏ qua hoàn toàn matching ngoài khoảng khung [sf, ef] của vùng k
                if frame_idx < sf or (ef is not None and frame_idx > ef):
                    st["prev_present"] = False
                    st["cand_streak"] = 0
                    st["initialized"] = False
                    tracks_per_box[k].append(
                        FrameTrack(
                            x=st["prev_x"],
                            y=st["prev_y"],
                            w=bw,
                            h=bh,
                            present=False,
                            score=0.0,
                        )
                    )
                    continue

                accepted = False
                best_x = st["prev_x"]
                best_y = st["prev_y"]
                best_score = 0.0

                # Bước 1: Tìm cục bộ ±48px (nếu khung hình trước hiện diện hoặc khung đầu tiên quanh vị trí mẫu)
                if st["prev_present"] or not st["initialized"]:
                    lx, ly, lsc = _match_local_cpu(
                        rgb, tmpl, st["prev_x"], st["prev_y"], search_radius=local_radius
                    )
                    best_x, best_y, best_score = lx, ly, lsc
                    if lsc >= local_thresh:
                        accepted = True
                        st["cand_streak"] = 0

                # Bước 2: Tái phát hiện toàn khung hình (bắt nhảy góc / hiện lại sau khi ẩn)
                if not accepted:
                    if use_gpu and gpu_matcher is not None:
                        gx, gy, gsc = gpu_matcher.match(rgb, frame_idx, k)
                    else:
                        gx, gy, gsc = _match_global_cpu(rgb, tmpl)

                    if gsc > best_score:
                        best_x, best_y, best_score = gx, gy, gsc

                    if gsc >= global_lock_thresh:
                        accepted = True
                        st["cand_streak"] = 0
                    elif st["prev_present"] and gsc >= hide_thresh and (
                        abs(gx - st["prev_x"]) <= 10 and abs(gy - st["prev_y"]) <= 10
                    ):
                        # Trễ ngưỡng (hysteresis) giữ ổn định khi logo đứng cùng chỗ gặp nền phức tạp thoáng qua
                        accepted = True
                        st["cand_streak"] = 0
                    elif gsc >= max(hide_thresh + 0.03, 0.37):
                        # Xác nhận ứng viên bền vững qua 2 khung hình liên tiếp trước khi khóa vị trí nhảy yếu
                        if (
                            st["cand_streak"] > 0
                            and abs(gx - st["cand_x"]) <= 6
                            and abs(gy - st["cand_y"]) <= 6
                        ):
                            st["cand_streak"] += 1
                        else:
                            st["cand_x"] = gx
                            st["cand_y"] = gy
                            st["cand_streak"] = 1
                            st["cand_frame"] = frame_idx

                        if st["cand_streak"] >= 2:
                            accepted = True
                            # Lấp ngược 1 khung hình đầu của ứng viên nếu ngay trước đó (và vẫn trong khoảng [sf, ef])
                            if (
                                st["cand_frame"] == frame_idx - 1
                                and (frame_idx - 1) >= sf
                                and len(tracks_per_box[k]) > 0
                                and not tracks_per_box[k][-1].present
                            ):
                                tracks_per_box[k][-1].x = st["cand_x"]
                                tracks_per_box[k][-1].y = st["cand_y"]
                                tracks_per_box[k][-1].present = True
                    else:
                        st["cand_streak"] = 0

                st["initialized"] = True
                if accepted:
                    st["prev_x"] = best_x
                    st["prev_y"] = best_y
                    st["prev_present"] = True
                    tracks_per_box[k].append(
                        FrameTrack(
                            x=best_x,
                            y=best_y,
                            w=bw,
                            h=bh,
                            present=True,
                            score=float(best_score),
                        )
                    )
                    active_span = (
                        max(1, ef - sf + 1)
                        if ef is not None
                        else max(1, max(est_total, frame_idx + 1) - sf)
                    )
                    _record_aligned_sample(
                        sample_stores[k],
                        rgb,
                        best_x,
                        best_y,
                        bw,
                        bh,
                        best_score,
                        frame_idx,
                        max(est_total, frame_idx + 1),
                        ring_pad,
                        range_start=sf,
                        range_span=active_span,
                    )
                else:
                    st["prev_present"] = False
                    tracks_per_box[k].append(
                        FrameTrack(
                            x=st["prev_x"],
                            y=st["prev_y"],
                            w=bw,
                            h=bh,
                            present=False,
                            score=float(best_score),
                        )
                    )

            frame_idx += 1
            if progress_cb and (frame_idx % report_step == 0):
                frac = min(0.99, frame_idx / float(max(est_total, frame_idx)))
                progress_cb(frac, frame_idx, max(est_total, frame_idx))

    if progress_cb:
        progress_cb(1.0, frame_idx, max(est_total, frame_idx))

    results = []
    for k in range(num_boxes):
        bx, by, bw, bh = clamped_boxes[k]
        sf, ef = norm_ranges[k]
        tracks = _postprocess_tracks(tracks_per_box[k], width, height)

        # Khóa cứng present=False bên ngoài khoảng [sf, ef] sau bước lọc trung vị
        if sf > 0 or ef is not None:
            for t_i, tr in enumerate(tracks):
                if t_i < sf or (ef is not None and t_i > ef):
                    tr.present = False

        present_frames = 0
        jump_count = 0
        moving_frames = 0
        prev_p = None
        for tr in tracks:
            if tr.present:
                present_frames += 1
                if prev_p is not None:
                    dx = abs(tr.x - prev_p.x)
                    dy = abs(tr.y - prev_p.y)
                    if dx > 32 or dy > 32:
                        jump_count += 1
                    elif dx > 1 or dy > 1:
                        moving_frames += 1
                prev_p = tr
            else:
                prev_p = None

        aligned = _finalize_aligned_samples(sample_stores[k], bw, bh, ring_pad, max_samples=32)
        results.append(
            WatermarkTrackResult(
                box_index=k,
                ref_box=(bx, by, bw, bh),
                tracks=tracks,
                aligned_samples=aligned,
                ring_pad=ring_pad,
                present_frames=present_frames,
                jump_count=jump_count,
                moving_frames=moving_frames,
            )
        )

    return results


def _compute_roi_box_local(width, height, bx, by, bw, bh, pad_override=None):
    """Bản sao nhẹ của compute_roi_box để dynamic_tracker độc lập không tạo vòng import."""
    bx = max(0, min(width - 1, int(bx)))
    by = max(0, min(height - 1, int(by)))
    bw = max(1, min(width - bx, int(bw)))
    bh = max(1, min(height - by, int(bh)))

    pad = int(pad_override) if pad_override is not None else max(48, min(96, max(bw, bh) // 2))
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

    return (rx, ry, rw, rh)


def _split_moving_run(tracks, run_start, run_end, width, height, max_roi_side, max_chunk_len):
    """Chia một đoạn logo trôi liên tục [run_start, run_end) thành các micro-chunk có Union ROI <= max_roi_side."""
    if run_end <= run_start:
        return []

    sample_tr = tracks[run_start]
    _, _, single_rw, single_rh = _compute_roi_box_local(
        width, height, sample_tr.x, sample_tr.y, sample_tr.w, sample_tr.h, pad_override=48
    )
    eff_max_w = min(max(8, width - (width % 8)), max(int(max_roi_side), single_rw + 48))
    eff_max_h = min(max(8, height - (height % 8)), max(int(max_roi_side), single_rh + 48))

    chunks = []
    cur = run_start
    while cur < run_end:
        t0 = tracks[cur]
        ux0, uy0 = t0.x, t0.y
        ux1, uy1 = t0.x + t0.w, t0.y + t0.h
        best_roi = _compute_roi_box_local(
            width, height, ux0, uy0, ux1 - ux0, uy1 - uy0, pad_override=48
        )
        nxt = cur + 1
        while nxt < run_end and (nxt - cur) < max_chunk_len:
            tn = tracks[nxt]
            nux0 = min(ux0, tn.x)
            nuy0 = min(uy0, tn.y)
            nux1 = max(ux1, tn.x + tn.w)
            nuy1 = max(uy1, tn.y + tn.h)
            cand_roi = _compute_roi_box_local(
                width, height, nux0, nuy0, nux1 - nux0, nuy1 - nuy0, pad_override=48
            )
            if cand_roi[2] <= eff_max_w and cand_roi[3] <= eff_max_h:
                ux0, uy0, ux1, uy1 = nux0, nuy0, nux1, nuy1
                best_roi = cand_roi
                nxt += 1
            else:
                break
        chunks.append((cur, nxt, best_roi))
        cur = nxt

    # Cân bằng micro-chunk cuối nếu quá ngắn (< 8 khung hình) để ProPainter có đủ ngữ cảnh thời gian
    if len(chunks) >= 2:
        s1, e1, _ = chunks[-2]
        s2, e2, _ = chunks[-1]
        if (e2 - s2) < 8 and (e1 - s1) >= 12:
            mid = s1 + (e2 - s1) // 2
            if (mid - s1) <= max_chunk_len and (e2 - mid) <= max_chunk_len:
                def _union_roi(a, b):
                    ux0 = min(tracks[k].x for k in range(a, b))
                    uy0 = min(tracks[k].y for k in range(a, b))
                    ux1 = max(tracks[k].x + tracks[k].w for k in range(a, b))
                    uy1 = max(tracks[k].y + tracks[k].h for k in range(a, b))
                    return _compute_roi_box_local(
                        width, height, ux0, uy0, ux1 - ux0, uy1 - uy0, pad_override=48
                    )

                r1 = _union_roi(s1, mid)
                r2 = _union_roi(mid, e2)
                if (
                    r1[2] <= eff_max_w
                    and r1[3] <= eff_max_h
                    and r2[2] <= eff_max_w
                    and r2[3] <= eff_max_h
                ):
                    chunks[-2] = (s1, mid, r1)
                    chunks[-1] = (mid, e2, r2)

    segments = []
    for cs, ce, roi_box in chunks:
        positions = [(tracks[k].x, tracks[k].y) for k in range(cs, ce)]
        segments.append(
            TrackSegment(
                kind="moving",
                start=cs,
                end=ce,
                roi_box=roi_box,
                static_pos=None,
                positions=positions,
            )
        )
    return segments


def segment_trajectory(tracks, width, height, max_roi_side=352, max_chunk_len=100):
    """
    Phân đoạn quỹ đạo theo dõi thành các đoạn tối ưu:
    - 'skip': đoạn logo ẩn (present == False) -> giữ 100% khung hình gốc.
    - 'static': đoạn logo đứng yên trong phạm vi ±2px -> 1 ROI cố định siêu gọn.
    - 'moving': đoạn logo trôi liên tục -> micro-chunk có Union ROI <= max_roi_side (bội số của 8)
      kèm tọa độ riêng từng khung hình (x_t, y_t).
    """
    n = len(tracks)
    if n == 0:
        return []

    segments = []
    i = 0
    while i < n:
        if not tracks[i].present:
            j = i + 1
            while j < n and not tracks[j].present:
                j += 1
            segments.append(TrackSegment(kind="skip", start=i, end=j))
            i = j
            continue

        # Tìm đoạn hiện diện liên tục không có bước nhảy góc (> 32px)
        run_end = i + 1
        while run_end < n and tracks[run_end].present:
            if (
                abs(tracks[run_end].x - tracks[run_end - 1].x) > 32
                or abs(tracks[run_end].y - tracks[run_end - 1].y) > 32
            ):
                break
            run_end += 1

        # Phân tách đoạn liên tục [i, run_end) thành static (±2px) và moving
        cur = i
        while cur < run_end:
            # Kiểm tra khả năng mở rộng đoạn đứng yên (±2px -> biên độ <= 4px)
            st_end = cur + 1
            min_x = max_x = tracks[cur].x
            min_y = max_y = tracks[cur].y
            while st_end < run_end:
                nmin_x = min(min_x, tracks[st_end].x)
                nmax_x = max(max_x, tracks[st_end].x)
                nmin_y = min(min_y, tracks[st_end].y)
                nmax_y = max(max_y, tracks[st_end].y)
                if (nmax_x - nmin_x) <= 4 and (nmax_y - nmin_y) <= 4:
                    min_x, max_x, min_y, max_y = nmin_x, nmax_x, nmin_y, nmax_y
                    st_end += 1
                else:
                    break

            st_len = st_end - cur
            if st_len >= 8 or (cur == i and st_end == run_end):
                med_x = int(round(float(np.median([tracks[k].x for k in range(cur, st_end)]))))
                med_y = int(round(float(np.median([tracks[k].y for k in range(cur, st_end)]))))
                bw, bh = tracks[cur].w, tracks[cur].h
                roi_box = _compute_roi_box_local(width, height, med_x, med_y, bw, bh)
                segments.append(
                    TrackSegment(
                        kind="static",
                        start=cur,
                        end=st_end,
                        roi_box=roi_box,
                        static_pos=(med_x, med_y),
                        positions=[(med_x, med_y)] * st_len,
                    )
                )
                cur = st_end
            else:
                # Gom đoạn chuyển động cho tới khi gặp lại đoạn đứng yên >= 12 khung hình hoặc hết run_end
                mov_end = st_end
                while mov_end < run_end:
                    # Nhìn trước xem từ mov_end có một đoạn đứng yên >= 12 khung hình không
                    la_end = mov_end + 1
                    lmin_x = lmax_x = tracks[mov_end].x
                    lmin_y = lmax_y = tracks[mov_end].y
                    while la_end < run_end and (la_end - mov_end) < 12:
                        lmin_x = min(lmin_x, tracks[la_end].x)
                        lmax_x = max(lmax_x, tracks[la_end].x)
                        lmin_y = min(lmin_y, tracks[la_end].y)
                        lmax_y = max(lmax_y, tracks[la_end].y)
                        if (lmax_x - lmin_x) <= 4 and (lmax_y - lmin_y) <= 4:
                            la_end += 1
                        else:
                            break
                    if (la_end - mov_end) >= 12:
                        break
                    mov_end += 1

                segments.extend(
                    _split_moving_run(
                        tracks, cur, mov_end, width, height, max_roi_side, max_chunk_len
                    )
                )
                cur = mov_end

        i = run_end

    return segments


def extract_present_segments(
    tracks: list[FrameTrack],
    fps: float,
    duration_sec: float,
    min_gap_sec: float = 0.25,
) -> list[list[float]]:
    """
    Trích xuất các đoạn thời gian [start_sec, end_sec] có watermark hiện diện từ danh sách FrameTrack,
    gộp các khoảng đứt nhỏ <= min_gap_sec để hiển thị mượt trên timeline.
    """
    n_tr = len(tracks)
    if n_tr <= 0:
        return []
    safe_fps = max(1.0, float(fps))
    gap_frames = max(1, int(round(min_gap_sec * safe_fps)))

    raw_runs: list[list[int]] = []
    i = 0
    while i < n_tr:
        if not tracks[i].present:
            i += 1
            continue
        j = i + 1
        while j < n_tr and tracks[j].present:
            j += 1
        if raw_runs and (i - raw_runs[-1][1] - 1) <= gap_frames:
            raw_runs[-1][1] = j - 1
        else:
            raw_runs.append([i, j - 1])
        i = j

    out_segs: list[list[float]] = []
    max_t = float(duration_sec) if duration_sec > 0 else (n_tr / safe_fps)
    for sf, ef in raw_runs:
        s_sec = round(max(0.0, sf / safe_fps), 3)
        e_sec = round(min(max_t, (ef + 1) / safe_fps), 3)
        if e_sec <= s_sec:
            e_sec = round(min(max_t, s_sec + (1.0 / safe_fps)), 3)
        if e_sec > s_sec:
            out_segs.append([s_sec, e_sec])
    return out_segs


def save_track_cache(
    cache_path: str | Path,
    video_path: str | Path,
    width: int,
    height: int,
    fps: float,
    total_frames: int,
    duration_sec: float,
    track_results: list[WatermarkTrackResult],
) -> Path:
    """
    Lưu toàn bộ tọa độ watermark theo từng khung hình (tracks + aligned_samples .npz)
    để UI hiển thị preview và bước chạy xóa nạp lại ngay không cần dò lại từ đầu.
    """
    out_json = Path(cache_path).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    npz_name = f"{out_json.stem}.npz"
    out_npz = out_json.with_name(npz_name)

    npz_payload: dict[str, np.ndarray] = {}
    regions_payload: list[dict] = []
    safe_fps = max(1.0, float(fps))

    for idx, tr_res in enumerate(track_results):
        if isinstance(tr_res.aligned_samples, np.ndarray) and tr_res.aligned_samples.size > 0:
            npz_payload[f"samples_{idx}"] = tr_res.aligned_samples.astype(np.float16, copy=False)

        compact_tracks = [
            [int(t.x), int(t.y), int(t.w), int(t.h), 1 if t.present else 0, round(float(t.score), 3)]
            for t in tr_res.tracks
        ]
        segs = extract_present_segments(tr_res.tracks, safe_fps, duration_sec)
        regions_payload.append(
            {
                "box_index": int(idx),
                "samples_key": f"samples_{idx}",
                "ref_box": [int(v) for v in tr_res.ref_box],
                "ring_pad": int(tr_res.ring_pad),
                "present_frames": int(tr_res.present_frames),
                "jump_count": int(tr_res.jump_count),
                "moving_frames": int(tr_res.moving_frames),
                "segments": segs,
                "tracks": compact_tracks,
            }
        )

    has_npz = bool(npz_payload)
    if has_npz:
        np.savez_compressed(out_npz, **npz_payload)

    payload = {
        "version": 1,
        "video_path": str(Path(video_path).resolve()),
        "width": int(width),
        "height": int(height),
        "fps": round(safe_fps, 4),
        "total_frames": int(total_frames),
        "duration": round(float(duration_sec), 3),
        "samples_file": npz_name if has_npz else None,
        "regions": regions_payload,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return out_json


def load_track_cache(cache_path: str | Path) -> tuple[dict, list[WatermarkTrackResult]]:
    """
    Nạp lại dữ liệu track đã quét từ save_track_cache thành danh sách WatermarkTrackResult.
    """
    in_json = Path(cache_path).resolve()
    payload = json.loads(in_json.read_text(encoding="utf-8"))
    samples_file = payload.get("samples_file")
    npz_data = None
    if samples_file:
        npz_path = in_json.with_name(str(samples_file))
        if npz_path.is_file():
            npz_data = np.load(npz_path, allow_pickle=False)

    results: list[WatermarkTrackResult] = []
    try:
        for idx, reg in enumerate(payload.get("regions") or []):
            tracks = [
                FrameTrack(
                    x=int(row[0]),
                    y=int(row[1]),
                    w=int(row[2]),
                    h=int(row[3]),
                    present=bool(row[4]),
                    score=float(row[5]) if len(row) > 5 else 1.0,
                )
                for row in (reg.get("tracks") or [])
            ]
            key = str(reg.get("samples_key") or f"samples_{idx}")
            if npz_data is not None and key in npz_data.files:
                aligned = npz_data[key].astype(np.float32)
            else:
                bw, bh = (int(reg["ref_box"][2]), int(reg["ref_box"][3])) if len(reg.get("ref_box") or []) == 4 else (32, 32)
                rpad = int(reg.get("ring_pad", 16))
                aligned = np.zeros((0, bh + 2 * rpad, bw + 2 * rpad, 3), dtype=np.float32)

            ref_box = tuple(int(v) for v in (reg.get("ref_box") or [0, 0, 16, 16]))
            results.append(
                WatermarkTrackResult(
                    box_index=int(reg.get("box_index", idx)),
                    ref_box=ref_box,
                    tracks=tracks,
                    aligned_samples=aligned,
                    ring_pad=int(reg.get("ring_pad", 16)),
                    present_frames=int(reg.get("present_frames", sum(1 for t in tracks if t.present))),
                    jump_count=int(reg.get("jump_count", 0)),
                    moving_frames=int(reg.get("moving_frames", 0)),
                )
            )
    finally:
        if npz_data is not None:
            npz_data.close()

    return payload, results
