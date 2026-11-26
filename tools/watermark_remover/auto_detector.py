"""
Bộ Tự Động Nhận Dạng Vùng Xóa Watermark & Chữ (Auto-Detect 2 Tầng) cho LunaMedia:
- Tầng 1 (0 MB tải thêm, luôn có trên mọi máy Tier 0 -> Tier 4):
  * Quét toàn video (`--scope full`): phân tích độ bền vững Gradient Sobel (Gx, Gy) + dấu hiệu
    High-Pass (`L - Blur(L)`) theo cửa sổ trượt thời gian để bắt cả logo đục, logo chữ trắng bán
    trong suốt, logo xuất hiện theo khoảng giây (`StartSeconds`..`EndSeconds`) và logo nhảy góc.
  * Quét khung đang xem (`--scope frame`): kết hợp MSER + Morphological Top-Hat/Black-Hat + mật độ
    cạnh chữ cứng/banner quanh `--ref_time` (tập trung dải phụ đề dưới/trên và 4 góc).
  * Chống nhận nhầm (Anti-False-Positive): kiểm tra chuyển động nền (`median_bg_motion`), siết ngưỡng
    vùng trung tâm 40%, lọc theo kích thước `>= 20x12`, `0.08% <= area <= 32%`, trả về `regions: []`
    trên video hoàn toàn sạch.
- Tầng 2 (Tùy chọn ONNX qua `onnxruntime` nếu người dùng có tệp `.onnx` trong `models/`):
  * Tự nạp mô hình DBNet/OCR/YOLO/Watermark `.onnx` (CUDA hoặc CPU) và hợp nhất NMS/IoU với Tầng 1.
- Liên kết `dynamic_tracker.py` (khi `--scope full` có 1..3 ứng viên) để suy luận chính xác
  `start_seconds`, `end_seconds`, `is_dynamic` và `suggest_dynamic`, xuất đúng 1 dòng JSON UTF-8.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import av
import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _emit_progress(percent: int, stage: str) -> None:
    """Gửi tiến độ về stderr để stdout vẫn giữ đúng 1 dòng JSON hợp lệ khi chạy --json."""
    pct = max(0, min(99, int(percent)))
    print(f"LUNAMEDIA_PROGRESS|{pct}|{stage}", file=sys.stderr, flush=True)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def _probe_video_meta(video_path: Path) -> tuple[int, int, int, float, float]:
    """Đọc (total_frames, width, height, fps, duration_sec) từ video qua PyAV."""
    with av.open(str(video_path)) as container:
        vs = next((s for s in container.streams if s.type == "video"), None)
        if vs is None:
            raise ValueError(f"Không tìm thấy luồng hình trong video: {video_path}")

        rate = vs.average_rate or vs.base_rate or vs.guessed_rate
        fps = float(rate) if rate and float(rate) > 0 else 30.0
        width = int(vs.codec_context.width or 0)
        height = int(vs.codec_context.height or 0)

        duration_sec = 0.0
        if vs.duration and vs.time_base:
            duration_sec = float(vs.duration * vs.time_base)
        elif container.duration:
            duration_sec = float(container.duration) / float(av.time_base)

        total_frames = int(vs.frames or 0)
        if total_frames <= 0 and duration_sec > 0.0:
            total_frames = int(round(duration_sec * fps))
        if duration_sec <= 0.0 and total_frames > 0:
            duration_sec = float(total_frames) / max(1.0, fps)

        return total_frames, width, height, fps, max(0.0, duration_sec)


def _sample_frames_for_detection(
    video_path: Path,
    scope: str,
    ref_time: float,
    perf_profile: str,
    total_frames: int,
    width: int,
    height: int,
    fps: float,
    duration_sec: float,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> tuple[list[np.ndarray], list[float], int, int, int, float]:
    """
    Lấy mẫu khung hình thu nhỏ (cạnh dài <= 640px) phục vụ nhận diện nhanh:
    - scope == 'full': lấy ~20..28 khung hình phân bố đều dọc video.
    - scope == 'frame': lấy ~9 khung hình quanh ref_time.
    - crop_rect != None: cắt đúng (cx0, cy0, cw, ch) giữ nét gốc 1:1 tới 640px.
    Trả về (frames_rgb_small, timestamps_sec, ref_idx, aw, ah, scale).
    """
    src_w = crop_rect[2] if crop_rect is not None else width
    src_h = crop_rect[3] if crop_rect is not None else height
    long_side = max(1, max(src_w, src_h))
    scale = min(1.0, 640.0 / float(long_side))
    aw = max(32, int(round(src_w * scale)))
    ah = max(32, int(round(src_h * scale)))

    def _to_small(frame_av) -> np.ndarray:
        rgb = frame_av.to_ndarray(format="rgb24")
        if crop_rect is not None:
            cx0, cy0, cw_r, ch_r = crop_rect
            rgb = rgb[cy0 : cy0 + ch_r, cx0 : cx0 + cw_r]
        if rgb.shape[1] != aw or rgb.shape[0] != ah:
            return cv2.resize(rgb, (aw, ah), interpolation=cv2.INTER_AREA)
        return rgb

    frames_small: list[np.ndarray] = []
    timestamps: list[float] = []

    with av.open(str(video_path)) as container:
        vs = next((s for s in container.streams if s.type == "video"), None)
        if vs is None:
            return [], [], 0, aw, ah, scale
        vs.thread_type = "AUTO"
        tb = float(vs.time_base) if vs.time_base else (1.0 / max(1.0, fps))

        if scope == "frame":
            target_t = max(0.0, min(duration_sec if duration_sec > 0 else ref_time, float(ref_time)))
            win_lo = max(0.0, target_t - 0.65)
            win_hi = target_t + 0.65
            if duration_sec > 0:
                win_hi = min(duration_sec, win_hi)

            # Video ngắn: giải mã tuần tự 1 lượt để không bị keyframe seek nhảy về 0
            if total_frames > 0 and total_frames <= 320:
                candidates: list[tuple[float, np.ndarray]] = []
                for idx, fr in enumerate(container.decode(vs)):
                    t_sec = float(fr.pts * tb) if fr.pts is not None else (idx / max(1.0, fps))
                    if t_sec >= win_lo - 0.1 and t_sec <= win_hi + 0.1:
                        candidates.append((t_sec, _to_small(fr)))
                    elif t_sec > win_hi + 0.25 and candidates:
                        break
                if len(candidates) > 9:
                    picks = np.linspace(0, len(candidates) - 1, 9, dtype=int)
                    candidates = [candidates[p] for p in picks]
                for t_s, arr in candidates:
                    timestamps.append(t_s)
                    frames_small.append(arr)
            else:
                seek_t = max(0.0, win_lo - 0.5)
                try:
                    container.seek(int(seek_t / tb), stream=vs, backward=True, any_frame=False)
                except av.AVError:
                    pass
                candidates = []
                for idx, fr in enumerate(container.decode(vs)):
                    t_sec = float(fr.pts * tb) if fr.pts is not None else (seek_t + idx / max(1.0, fps))
                    if t_sec >= win_lo - 0.05:
                        candidates.append((t_sec, _to_small(fr)))
                    if (t_sec > win_hi and len(candidates) >= 5) or len(candidates) >= 36:
                        break
                if len(candidates) > 9:
                    picks = np.linspace(0, len(candidates) - 1, 9, dtype=int)
                    candidates = [candidates[p] for p in picks]
                for t_s, arr in candidates:
                    timestamps.append(t_s)
                    frames_small.append(arr)
        else:
            num_samples = 20 if perf_profile == "eco" else 28
            if total_frames > 0 and total_frames <= 320:
                want_n = min(num_samples, total_frames)
                pick_indices = set(np.linspace(0, total_frames - 1, want_n, dtype=int).tolist())
                for idx, fr in enumerate(container.decode(vs)):
                    if idx in pick_indices:
                        t_sec = float(fr.pts * tb) if fr.pts is not None else (idx / max(1.0, fps))
                        timestamps.append(t_sec)
                        frames_small.append(_to_small(fr))
            elif duration_sec > 0.5:
                seen_pts: set[int] = set()
                target_times = [duration_sec * (i + 0.5) / float(num_samples) for i in range(num_samples)]
                # Đảm bảo khung hình tại mốc ref_time (nơi người dùng vừa khoanh) luôn có mặt trong tập mẫu
                clamped_ref = max(0.0, min(duration_sec, float(ref_time)))
                if all(abs(t - clamped_ref) > 0.35 for t in target_times):
                    target_times.append(clamped_ref)
                    target_times.sort()
                for target_t in target_times:
                    try:
                        container.seek(int(target_t / tb), stream=vs, backward=True, any_frame=False)
                    except av.AVError:
                        continue
                    best_fr = None
                    best_t = target_t
                    for step_k, fr in enumerate(container.decode(vs)):
                        pts_k = int(fr.pts) if fr.pts is not None else -1
                        t_sec = float(fr.pts * tb) if fr.pts is not None else target_t
                        best_fr = fr
                        best_t = t_sec
                        if t_sec >= target_t - 0.12 or step_k >= 10:
                            break
                    if best_fr is not None:
                        pts_key = int(best_fr.pts) if best_fr.pts is not None else int(round(best_t * 1000))
                        if pts_key not in seen_pts:
                            seen_pts.add(pts_key)
                            timestamps.append(best_t)
                            frames_small.append(_to_small(best_fr))

        # Fallback giải mã tuần tự nếu seek trả về quá ít khung hình (ví dụ GOP dài / thiếu index)
        if len(frames_small) < (1 if scope == "frame" else 6):
            frames_small.clear()
            timestamps.clear()
            with av.open(str(video_path)) as c2:
                vs2 = next((s for s in c2.streams if s.type == "video"), None)
                if vs2 is not None:
                    vs2.thread_type = "AUTO"
                    tb2 = float(vs2.time_base) if vs2.time_base else (1.0 / max(1.0, fps))
                    stride = max(1, (total_frames // 24) if total_frames > 24 else 1)
                    for idx, fr in enumerate(c2.decode(vs2)):
                        if idx % stride == 0:
                            t_sec = float(fr.pts * tb2) if fr.pts is not None else (idx / max(1.0, fps))
                            timestamps.append(t_sec)
                            frames_small.append(_to_small(fr))
                            if len(frames_small) >= 28:
                                break

    if not frames_small:
        return [], [], 0, aw, ah, scale

    ref_idx = 0
    best_dist = float("inf")
    for idx, t_s in enumerate(timestamps):
        d = abs(float(t_s) - float(ref_time))
        if d < best_dist:
            best_dist = d
            ref_idx = idx
    return frames_small, timestamps, ref_idx, aw, ah, scale


def _is_peripheral_box(bx: int, by: int, bw: int, bh: int, w: int, h: int) -> bool:
    cx = bx + 0.5 * bw
    cy = by + 0.5 * bh
    in_margin_x = cx <= 0.22 * w or cx >= 0.78 * w or bx <= 0.06 * w or (bx + bw) >= 0.94 * w
    in_margin_y = cy <= 0.22 * h or cy >= 0.74 * h or by <= 0.06 * h or (by + bh) >= 0.94 * h
    return in_margin_x or in_margin_y


def _is_center_box(bx: int, by: int, bw: int, bh: int, w: int, h: int) -> bool:
    cx = bx + 0.5 * bw
    cy = by + 0.5 * bh
    return (0.28 * w <= cx <= 0.72 * w) and (0.24 * h <= cy <= 0.72 * h) and not _is_peripheral_box(
        bx, by, bw, bh, w, h
    )


def _compute_text_stroke_metrics(luma_u8: np.ndarray, bx: int, by: int, bw: int, bh: int) -> tuple[float, float]:
    """
    Đo mật độ nét chữ/viền sắc nét & độ tương phản cục bộ bên trong hộp so với viền ngoài.
    Trả về (stroke_score [0..1], border_contrast).
    """
    ah, aw = luma_u8.shape[:2]
    x0, y0 = max(0, bx), max(0, by)
    x1, y1 = min(aw, bx + bw), min(ah, by + bh)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0.0, 0.0

    patch = luma_u8[y0:y1, x0:x1]
    k_w = max(5, min(15, (bw // 3) | 1))
    k_h = max(3, min(9, (bh // 3) | 1))
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
    tophat = cv2.morphologyEx(patch, cv2.MORPH_TOPHAT, se)
    blackhat = cv2.morphologyEx(patch, cv2.MORPH_BLACKHAT, se)
    stroke_map = np.maximum(tophat, blackhat).astype(np.float32)

    gx = cv2.Sobel(patch.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    active_stroke = float(np.mean(stroke_map > 24.0))
    sharp_edge = float(np.mean(grad > 34.0))
    p90_stroke = float(np.percentile(stroke_map, 90))
    stroke_score = min(1.0, 0.55 * min(1.0, active_stroke * 3.0) + 0.45 * min(1.0, sharp_edge * 2.5))

    pad = 6
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(aw, x1 + pad), min(ah, y1 + pad)
    ring_vals = []
    if y0 > ry0:
        ring_vals.append(luma_u8[ry0:y0, rx0:rx1].reshape(-1))
    if ry1 > y1:
        ring_vals.append(luma_u8[y1:ry1, rx0:rx1].reshape(-1))
    if x0 > rx0:
        ring_vals.append(luma_u8[y0:y1, rx0:x0].reshape(-1))
    if rx1 > x1:
        ring_vals.append(luma_u8[y0:y1, x1:rx1].reshape(-1))
    ring_std = float(np.std(np.concatenate(ring_vals))) if ring_vals else 0.0
    contrast_delta = max(0.0, p90_stroke - 0.25 * ring_std)
    return stroke_score, contrast_delta


def _detect_tier1_temporal(
    frames_small: list[np.ndarray],
    timestamps: list[float],
    aw: int,
    ah: int,
    roi_mode: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """
    Tầng 1 (Temporal Gradient Consistency + High-Pass Alpha Consistency) theo cửa sổ trượt thời gian.
    Áp dụng chặt chẽ định luật hòa trộn Alpha (cạnh watermark khóa cứng pixel khi nền xung quanh chuyển động,
    edge_std không vượt quá biên độ biến thiên nền xung quanh) để loại bỏ triệt để cảnh quay tĩnh trên tripod.
    """
    n_fr = len(frames_small)
    if n_fr < 3:
        return [], 0.0

    motion_pct = 85 if roi_mode else 65
    lumas = np.stack(
        [cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY).astype(np.float32) for fr in frames_small],
        axis=0,
    )
    frame_diffs = np.abs(lumas[1:] - lumas[:-1])
    per_pair_motion = [float(np.percentile(d, motion_pct)) for d in frame_diffs]
    median_bg_motion = float(np.median(per_pair_motion)) if per_pair_motion else 0.0

    # Video gần như đứng yên hoàn toàn: không tin vào độ bền thời gian thuần túy để tránh khoanh cảnh tĩnh
    if median_bg_motion < 0.8:
        return [], median_bg_motion

    gxs = np.empty_like(lumas)
    gys = np.empty_like(lumas)
    gs = np.empty_like(lumas)
    hps = np.empty_like(lumas)
    soft_signs = np.empty_like(lumas)

    for i in range(n_fr):
        li = lumas[i]
        gx = cv2.Sobel(li, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(li, cv2.CV_32F, 0, 1, ksize=3)
        g = np.hypot(gx, gy)
        blur = cv2.GaussianBlur(li, (15, 15), 3.0)
        hp = li - blur
        gxs[i] = gx
        gys[i] = gy
        gs[i] = g
        hps[i] = hp
        soft_signs[i] = hp / (np.abs(hp) + 8.0)

    win_size = min(n_fr, 8)
    win_indices: list[tuple[int, int]] = []
    if n_fr <= win_size:
        win_indices.append((0, n_fr))
    else:
        for s in range(0, n_fr - win_size + 1, 2):
            win_indices.append((s, s + win_size))
        if win_indices[-1][1] < n_fr:
            win_indices.append((n_fr - win_size, n_fr))
        win_indices.append((0, n_fr))

    best_score_map = np.zeros((ah, aw), dtype=np.float32)
    best_win_map = np.zeros((ah, aw), dtype=np.int32)
    best_gvec_map = np.zeros((ah, aw), dtype=np.float32)
    best_gcons_map = np.zeros((ah, aw), dtype=np.float32)
    best_hcons_map = np.zeros((ah, aw), dtype=np.float32)
    best_ring_motion_map = np.zeros((ah, aw), dtype=np.float32)
    best_pix_std_map = np.zeros((ah, aw), dtype=np.float32)
    win_pix_stds: list[np.ndarray] = []

    valid_windows = 0
    for w_idx, (s, e) in enumerate(win_indices):
        w_diffs = frame_diffs[s : max(s + 1, e - 1)]
        w_motion_vals = [float(np.percentile(d, motion_pct)) for d in w_diffs]
        w_motion = float(np.median(w_motion_vals)) if w_motion_vals else 0.0
        win_pix_std = np.std(lumas[s:e], axis=0)
        win_pix_stds.append(win_pix_std)
        if w_motion < 0.75:
            continue
        valid_windows += 1

        mean_gx = np.mean(gxs[s:e], axis=0)
        mean_gy = np.mean(gys[s:e], axis=0)
        mean_g = np.mean(gs[s:e], axis=0)
        g_vec = np.hypot(mean_gx, mean_gy)
        g_cons = g_vec / (mean_g + 6.0)

        mean_sign = np.abs(np.mean(soft_signs[s:e], axis=0))
        mean_hp = np.mean(np.abs(hps[s:e]), axis=0)

        # Kiểm tra nền xung quanh pixel có thực sự biến thiên theo thời gian trong đúng cửa sổ này không
        local_diff_mean = np.mean(w_diffs, axis=0)
        local_ring_motion = cv2.boxFilter(local_diff_mean, -1, (29, 29), normalize=True)
        local_ring_std = cv2.boxFilter(win_pix_std, -1, (29, 29), normalize=True)

        edge_sc = np.maximum(0.0, g_vec - 7.0) * (g_cons ** 2)
        hp_sc = np.maximum(0.0, mean_hp - 2.8) * (mean_sign ** 2) * 1.45
        sc = np.maximum(edge_sc, hp_sc)

        # Chỉ giữ điểm ảnh có cạnh/dấu khóa chặt pixel VÀ vùng lân cận có chuyển động nền thực sự
        consistent_mask = ((g_cons >= 0.76) | (mean_sign >= 0.74)) & (
            (local_ring_std >= 2.0) | (local_ring_motion >= 1.5)
        )
        sc = np.where(consistent_mask, sc, 0.0)

        better = sc > best_score_map
        best_score_map = np.where(better, sc, best_score_map)
        best_win_map = np.where(better, w_idx, best_win_map)
        best_gvec_map = np.where(better, g_vec, best_gvec_map)
        best_gcons_map = np.where(better, g_cons, best_gcons_map)
        best_hcons_map = np.where(better, mean_sign, best_hcons_map)
        best_ring_motion_map = np.where(better, local_ring_motion, best_ring_motion_map)
        best_pix_std_map = np.where(better, win_pix_std, best_pix_std_map)

    if valid_windows == 0 or float(np.max(best_score_map)) < 6.0:
        return [], median_bg_motion

    if roi_mode:
        # Trong vùng cắt nhỏ, watermark có thể chiếm >12% diện tích nên dùng p40 để tránh đẩy ngưỡng lên theo chính logo.
        bg_noise = float(np.percentile(best_score_map, 40))
        thresh = max(8.5, min(14.0, bg_noise * 2.2))
    else:
        bg_noise = float(np.percentile(best_score_map, 88))
        thresh = max(8.5, bg_noise * 2.4)
    binary = (best_score_map >= thresh).astype(np.uint8) * 255

    # Xóa điểm nhiễu 1-2px cô lập trước khi nối chữ cùng hàng (ngang) hoặc cùng cột (dọc xoay 90 độ)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k_connect_h = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
    k_connect_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11))
    connected = cv2.bitwise_or(
        cv2.dilate(binary, k_connect_h, iterations=1),
        cv2.dilate(binary, k_connect_v, iterations=1),
    )
    connected = cv2.morphologyEx(connected, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
    small_area = float(aw * ah)
    if roi_mode:
        min_w = 8
        min_h = 6
        max_w_lim = int(0.95 * aw)
        max_h_lim = int(0.95 * ah)
        max_area_lim = 0.92 * small_area
    else:
        min_w = max(8, int(round(20 * aw / 1280.0)))
        min_h = max(6, int(round(12 * ah / 720.0)))
        max_w_lim = int(0.58 * aw)
        max_h_lim = int(0.45 * ah)
        max_area_lim = 0.30 * small_area
    luma_ref_u8 = np.clip(np.median(lumas, axis=0), 0, 255).astype(np.uint8)

    # Thu thập các hộp thành phần liên thông; nếu 1 khối quá lớn (nền phòng tĩnh dính liền logo),
    # bóc tách đỉnh khóa cạnh cực chặt (g_cons >= 0.90, ngưỡng cao) bên trong khối đó.
    raw_boxes: list[tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area_box = float(bw * bh)
        if bw < min_w or bh < min_h:
            continue
        if bw > max_w_lim or bh > max_h_lim or area_box > max_area_lim:
            sub_sc = best_score_map[by : by + bh, bx : bx + bw]
            sub_gc = best_gcons_map[by : by + bh, bx : bx + bw]
            pos_vals = sub_sc[sub_sc >= thresh]
            if pos_vals.size > 0:
                hi_thr = max(thresh * 2.5, float(np.percentile(pos_vals, 85)))
                hi_bin = ((sub_sc >= hi_thr) & (sub_gc >= 0.90)).astype(np.uint8) * 255
                hi_bin = cv2.morphologyEx(hi_bin, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                hi_conn = cv2.bitwise_or(
                    cv2.dilate(hi_bin, k_connect_h, iterations=1),
                    cv2.dilate(hi_bin, k_connect_v, iterations=1),
                )
                hi_conn = cv2.morphologyEx(hi_conn, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
                n_sub, _, sub_stats, _ = cv2.connectedComponentsWithStats(hi_conn, connectivity=8)
                for sl in range(1, n_sub):
                    sbx = bx + int(sub_stats[sl, cv2.CC_STAT_LEFT])
                    sby = by + int(sub_stats[sl, cv2.CC_STAT_TOP])
                    sbw = int(sub_stats[sl, cv2.CC_STAT_WIDTH])
                    sbh = int(sub_stats[sl, cv2.CC_STAT_HEIGHT])
                    s_area = float(sbw * sbh)
                    if (
                        sbw >= min_w
                        and sbh >= min_h
                        and sbw <= max_w_lim
                        and sbh <= max_h_lim
                        and 0.0004 * small_area <= s_area <= max_area_lim
                    ):
                        raw_boxes.append((sbx, sby, sbw, sbh))
            continue
        if area_box < 0.0004 * small_area:
            continue
        raw_boxes.append((bx, by, bw, bh))

    candidates: list[dict[str, Any]] = []
    for bx, by, bw, bh in raw_boxes:

        patch_sc = best_score_map[by : by + bh, bx : bx + bw]
        patch_bin = binary[by : by + bh, bx : bx + bw] > 0
        fill_ratio = float(np.mean(patch_bin))
        if fill_ratio < 0.06:
            continue

        patch_gv = best_gvec_map[by : by + bh, bx : bx + bw]
        patch_gc = best_gcons_map[by : by + bh, bx : bx + bw]
        patch_hc = best_hcons_map[by : by + bh, bx : bx + bw]
        gv_thr = max(10.0, 0.25 * float(np.max(patch_gv)))
        strong_e = patch_gv > gv_thr
        if not np.any(strong_e):
            strong_e = patch_bin

        gc_p90 = float(np.percentile(patch_gc, 90))
        hc_p90 = float(np.percentile(patch_hc, 90))
        frac_g85 = float(np.mean(patch_gc[strong_e] >= 0.84))
        frac_h76 = float(np.mean(patch_hc[strong_e] >= 0.76))

        # Cổng 1: Watermark thật khóa cứng cạnh trên pixel (>= 84% nhất quán hướng hoặc >= 76% dấu alpha)
        # Đồng thời dấu high-pass (hc_p90) phải rõ nét (>= 0.60) để loại người đi/cành cây có dấu đổi chiều
        if not ((gc_p90 >= 0.86 and frac_g85 >= 0.36 and hc_p90 >= 0.60) or (hc_p90 >= 0.78 and frac_h76 >= 0.30)):
            continue

        # Xác định cửa sổ thời gian đạt cực đại của ứng viên này
        win_ids = best_win_map[by : by + bh, bx : bx + bw][patch_bin]
        peak_win = int(np.bincount(win_ids).argmax()) if win_ids.size > 0 else 0
        ws, we = win_indices[min(peak_win, len(win_indices) - 1)]
        peak_t = float(timestamps[min(len(timestamps) - 1, (ws + we) // 2)])

        # Cổng 2: Định luật Alpha — so sánh std cạnh với std vòng viền ngoài trong chính cửa sổ cực đại
        w_std = win_pix_stds[min(peak_win, len(win_pix_stds) - 1)]
        edge_std = float(np.median(w_std[by : by + bh, bx : bx + bw][strong_e]))
        pad_r = 10
        rx0, ry0 = max(0, bx - pad_r), max(0, by - pad_r)
        rx1, ry1 = min(aw, bx + bw + pad_r), min(ah, by + bh + pad_r)
        ring_parts = []
        if by > ry0:
            ring_parts.append(w_std[ry0:by, rx0:rx1].reshape(-1))
        if ry1 > by + bh:
            ring_parts.append(w_std[by + bh : ry1, rx0:rx1].reshape(-1))
        if bx > rx0:
            ring_parts.append(w_std[by : by + bh, rx0:bx].reshape(-1))
        if rx1 > bx + bw:
            ring_parts.append(w_std[by : by + bh, bx + bw : rx1].reshape(-1))
        ring_std = float(np.median(np.concatenate(ring_parts))) if ring_parts else 0.0

        # Loại cảnh quay tĩnh / người di chuyển / cạnh công trình trôi chậm:
        # Theo định luật Alpha I=(1-a)*BG + a*W:
        # - Khi nền biến thiên vừa: cạnh watermark có edge_std <= (1-a)*ring_std (hoặc <= 5.5 nếu đục).
        # - Khi video chuyển cảnh gắt (ring_std cao ~ 40..80), logo bán trong suốt (vd OpusClip) có edge_std > 20
        #   nhưng cạnh vẫn khóa chặt pixel (gc_p90 >= 0.92, frac_g85 >= 0.48) và edge_std <= 1.05 * ring_std.
        if ring_std < 2.2:
            continue
        if edge_std > max(5.5, 1.25 * ring_std):
            continue
        high_lock_semi_transparent = (
            gc_p90 >= 0.92 and frac_g85 >= 0.48 and edge_std <= 1.05 * ring_std
        )
        if not high_lock_semi_transparent:
            if edge_std > 20.0 or (edge_std > 15.0 and edge_std > 0.85 * ring_std):
                continue

        peak_sc = float(np.percentile(patch_sc, 95))
        active_gcons = float(np.mean(patch_gc[patch_bin]))
        active_hcons = float(np.mean(patch_hc[patch_bin]))
        ring_mot = float(np.percentile(best_ring_motion_map[by : by + bh, bx : bx + bw], 75))

        peak_luma_u8 = np.clip(lumas[min(len(lumas) - 1, (ws + we) // 2)], 0, 255).astype(np.uint8)
        stroke_sc, contrast_d = _compute_text_stroke_metrics(peak_luma_u8, bx, by, bw, bh)
        if stroke_sc < 0.12:
            stroke_sc_med, _ = _compute_text_stroke_metrics(luma_ref_u8, bx, by, bw, bh)
            stroke_sc = max(stroke_sc, stroke_sc_med)

        periph = _is_peripheral_box(bx, by, bw, bh, aw, ah)
        center = False if roi_mode else _is_center_box(bx, by, bw, bh, aw, ah)

        cons_best = max(active_gcons, active_hcons)
        lock_bonus = max(frac_g85, frac_h76)
        conf = (
            0.30 * min(1.0, peak_sc / 30.0)
            + 0.30 * min(1.0, max(0.0, (cons_best - 0.50) / 0.45))
            + 0.22 * min(1.0, lock_bonus / 0.85)
            + 0.10 * min(1.0, stroke_sc / 0.70)
            + 0.08 * min(1.0, ring_mot / 3.5)
        )
        if roi_mode:
            conf += 0.04
        elif periph:
            conf += 0.08
        elif center:
            conf -= 0.18
            if frac_g85 < 0.65 and stroke_sc < 0.35:
                conf -= 0.16

        if contrast_d < 4.0 and peak_sc < 14.0:
            conf -= 0.14

        conf = float(max(0.0, min(0.99, conf)))
        min_keep = 0.50 if roi_mode else (0.70 if center else 0.54)
        if conf < min_keep:
            continue

        candidates.append(
            {
                "x": bx,
                "y": by,
                "w": bw,
                "h": bh,
                "confidence": conf,
                "stroke_score": stroke_sc,
                "peak_time": peak_t,
                "source": "tier1_temporal",
            }
        )

    return candidates, median_bg_motion


def _detect_tier1_single_frame_text(
    frames_small: list[np.ndarray],
    timestamps: list[float],
    ref_idx: int,
    aw: int,
    ah: int,
    strict_static_mode: bool = False,
    roi_mode: bool = False,
) -> list[dict[str, Any]]:
    """
    Bộ dò chữ cứng / banner tại khung hình tham chiếu (`--scope frame`, hoặc bổ trợ video tĩnh):
    Kết hợp MSER (nhóm ký tự cùng hàng) + Morphological Top-Hat/Black-Hat ở 4 góc và dải trên/dưới.
    """
    if not frames_small:
        return []
    ref_rgb = frames_small[min(ref_idx, len(frames_small) - 1)]
    ref_t = float(timestamps[min(ref_idx, len(timestamps) - 1)]) if timestamps else 1.0
    luma_u8 = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    luma_f = luma_u8.astype(np.float32)

    # Nếu có nhiều khung quanh ref_time có chuyển động nền nhẹ, dùng độ bền cạnh làm trọng số bổ trợ
    local_cons = None
    local_gvec = None
    if len(frames_small) >= 3:
        sub_l = np.stack(
            [cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY).astype(np.float32) for fr in frames_small],
            axis=0,
        )
        sub_diffs = np.abs(sub_l[1:] - sub_l[:-1])
        sub_mot = float(np.median([np.percentile(d, 65) for d in sub_diffs]))
        if sub_mot >= 0.8:
            gxs = [cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3) for x in sub_l]
            gys = [cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3) for x in sub_l]
            gs = [np.hypot(gx, gy) for gx, gy in zip(gxs, gys)]
            mgx = np.mean(gxs, axis=0)
            mgy = np.mean(gys, axis=0)
            mg = np.mean(gs, axis=0)
            local_gvec = np.hypot(mgx, mgy)
            local_cons = local_gvec / (mg + 6.0)

    def _text_patch_regularity(x0: int, y0: int, bw: int, bh: int) -> tuple[float, float, float]:
        """Trả về (contrast_span, gx_gy_ratio, local_lock_frac) để loại bụi cây/mái nhà."""
        patch = luma_u8[y0 : y0 + bh, x0 : x0 + bw]
        p95, p50, p05 = np.percentile(patch, [95, 50, 5])
        c_span = max(float(p95 - p50), float(p50 - p05))
        gx_p = np.abs(cv2.Sobel(patch.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
        gy_p = np.abs(cv2.Sobel(patch.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
        gx_m = float(gx_p.mean())
        gy_m = float(gy_p.mean())
        if bh > 1.5 * bw:
            # Chữ xoay dọc 90 độ có nét ngang (gy) nổi trội hơn nét dọc (gx)
            gx_gy = max(gx_m / (gy_m + 1.0), gy_m / (gx_m + 1.0))
        else:
            gx_gy = gx_m / (gy_m + 1.0)
        lock_frac = 1.0
        if local_cons is not None and local_gvec is not None:
            pgv = local_gvec[y0 : y0 + bh, x0 : x0 + bw]
            pgc = local_cons[y0 : y0 + bh, x0 : x0 + bw]
            strong = pgv > max(8.0, 0.20 * float(pgv.max()))
            if np.any(strong):
                lock_frac = float(np.mean(pgc[strong] >= 0.80))
            else:
                lock_frac = 0.0
        return c_span, gx_gy, lock_frac

    # 1. Phát hiện chữ qua MSER (bắt các ký tự tương phản rõ cùng cực tính xếp thành hàng)
    mser = cv2.MSER_create(
        delta=5,
        min_area=max(10, int(0.00008 * aw * ah)),
        max_area=max(1200, int(0.25 * aw * ah)) if roi_mode else max(400, int(0.015 * aw * ah)),
    )
    _, bboxes = mser.detectRegions(luma_u8)

    max_char_w = aw * 0.45 if roi_mode else aw * 0.14
    max_char_h = ah * 0.65 if roi_mode else ah * 0.16
    char_boxes: list[tuple[int, int, int, int, float]] = []
    seen_char = set()
    for bx, by, bw, bh in bboxes:
        if bw < 3 or bh < 6 or bw > max_char_w or bh > max_char_h:
            continue
        ar = bw / float(max(1, bh))
        if ar < 0.12 or ar > 4.5:
            continue
        key = (bx // 2, by // 2, bw // 2, bh // 2)
        if key in seen_char:
            continue
        seen_char.add(key)

        patch = luma_u8[by : by + bh, bx : bx + bw]
        pad = 3
        ring = luma_u8[max(0, by - pad) : min(ah, by + bh + pad), max(0, bx - pad) : min(aw, bx + bw + pad)]
        signed_contrast = float(np.median(patch)) - float(np.median(ring))
        if abs(signed_contrast) < 20.0:
            continue
        char_boxes.append((int(bx), int(by), int(bw), int(bh), signed_contrast))

    # Gom các ký tự MSER nằm cùng dòng & cùng cực tính sáng/tối thành từ/dòng chữ
    char_boxes.sort(key=lambda b: (b[1], b[0]))
    n_chars = len(char_boxes)
    visited = [False] * n_chars
    candidates: list[dict[str, Any]] = []

    for i in range(n_chars):
        if visited[i]:
            continue
        group = [char_boxes[i]]
        visited[i] = True
        pol_i = 1 if char_boxes[i][4] >= 0 else -1
        changed = True
        while changed:
            changed = False
            gx0 = min(c[0] for c in group)
            gy0 = min(c[1] for c in group)
            gx1 = max(c[0] + c[2] for c in group)
            gy1 = max(c[1] + c[3] for c in group)
            gh = max(1, gy1 - gy0)
            gcy = 0.5 * (gy0 + gy1)

            for j in range(n_chars):
                if visited[j]:
                    continue
                cx, cy, cw, ch, c_sc = char_boxes[j]
                if (1 if c_sc >= 0 else -1) != pol_i:
                    continue
                ccy = cy + 0.5 * ch
                if abs(ccy - gcy) > 0.50 * max(gh, ch):
                    continue
                if max(gh, ch) / float(max(1, min(gh, ch))) > 2.0:
                    continue
                gap_x = max(0, max(cx - gx1, gx0 - (cx + cw)))
                if gap_x <= max(14, int(1.30 * max(gh, ch))):
                    group.append(char_boxes[j])
                    visited[j] = True
                    changed = True

        if len(group) < (4 if strict_static_mode else 3):
            continue

        heights_arr = np.array([c[3] for c in group], dtype=np.float32)
        h_cv = float(np.std(heights_arr) / max(1.0, float(np.mean(heights_arr))))
        if h_cv > 0.40:
            continue

        x0 = min(c[0] for c in group)
        y0 = min(c[1] for c in group)
        x1 = max(c[0] + c[2] for c in group)
        y1 = max(c[1] + c[3] for c in group)
        bw, bh = x1 - x0, y1 - y0
        max_mser_area = (0.90 if roi_mode else 0.28) * aw * ah
        if bw < 14 or bh < 8 or (bw * bh) > max_mser_area:
            continue

        c_span, gx_gy, lock_frac = _text_patch_regularity(x0, y0, bw, bh)
        if c_span < 58.0 or gx_gy < 0.90:
            continue
        if local_cons is not None and lock_frac < 0.28 and len(group) < 6:
            continue

        mean_contrast = float(np.mean([abs(c[4]) for c in group]))
        stroke_sc, _ = _compute_text_stroke_metrics(luma_u8, x0, y0, bw, bh)
        periph = _is_peripheral_box(x0, y0, bw, bh, aw, ah)
        in_sub_band = (y0 + 0.5 * bh >= 0.70 * ah) or (y0 + 0.5 * bh <= 0.24 * ah)

        if strict_static_mode and not roi_mode and not (periph or in_sub_band):
            continue

        conf = (
            0.34 * min(1.0, len(group) / 9.0)
            + 0.30 * min(1.0, mean_contrast / 65.0)
            + 0.24 * min(1.0, stroke_sc / 0.75)
            + 0.12 * min(1.0, gx_gy / 1.5)
        )
        if periph or in_sub_band:
            conf += 0.08
        if local_cons is not None:
            if lock_frac >= 0.55:
                conf += 0.12
            elif lock_frac < 0.30:
                conf -= 0.26

        conf = float(max(0.0, min(0.96, conf)))
        if conf >= (0.68 if strict_static_mode else 0.58):
            candidates.append(
                {
                    "x": x0,
                    "y": y0,
                    "w": bw,
                    "h": bh,
                    "confidence": conf,
                    "stroke_score": stroke_sc,
                    "peak_time": ref_t,
                    "source": "tier1_text_mser",
                }
            )

    # 2. Bổ sung Morphological Stroke (Top-Hat + Black-Hat) cho cả chữ ngang lẫn chữ dọc xoay 90 độ
    se_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    se_v = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 15))
    tophat = np.maximum(
        cv2.morphologyEx(luma_u8, cv2.MORPH_TOPHAT, se_h),
        cv2.morphologyEx(luma_u8, cv2.MORPH_TOPHAT, se_v),
    )
    blackhat = np.maximum(
        cv2.morphologyEx(luma_u8, cv2.MORPH_BLACKHAT, se_h),
        cv2.morphologyEx(luma_u8, cv2.MORPH_BLACKHAT, se_v),
    )
    stroke_m = np.maximum(tophat, blackhat).astype(np.float32)
    gx_abs = np.abs(cv2.Sobel(luma_f, cv2.CV_32F, 1, 0, ksize=3))
    gy_abs = np.abs(cv2.Sobel(luma_f, cv2.CV_32F, 0, 1, ksize=3))
    stroke_comb = np.minimum(stroke_m, np.maximum(gx_abs, gy_abs) * 0.9)

    if roi_mode:
        zone_mask = np.ones((ah, aw), dtype=bool)
        s_thresh = max(24.0, min(65.0, float(np.percentile(stroke_comb, 65)) * 1.40))
    else:
        zone_mask = np.zeros((ah, aw), dtype=bool)
        zone_mask[: int(0.22 * ah), :] = True
        zone_mask[int(0.72 * ah) :, :] = True
        zone_mask[:, : int(0.22 * aw)] = True
        zone_mask[:, int(0.78 * aw) :] = True
        s_thresh = max(28.0, float(np.percentile(stroke_comb, 95)) * 1.55)
    sbin = ((stroke_comb >= s_thresh) & zone_mask).astype(np.uint8) * 255
    sbin = cv2.morphologyEx(sbin, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    sconn = cv2.bitwise_or(
        cv2.dilate(sbin, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)), iterations=1),
        cv2.dilate(sbin, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 21)), iterations=1),
    )

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(sconn, connectivity=8)
    max_morph_w = int((0.94 if roi_mode else 0.55) * aw)
    max_morph_area = (0.90 if roi_mode else 0.25) * aw * ah
    for lbl in range(1, n_lbl):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw < 14 or bh < 7 or bw > max_morph_w or (bw * bh) > max_morph_area:
            continue
        c_span, gx_gy, lock_frac = _text_patch_regularity(bx, by, bw, bh)
        min_orient = 0.85 if bh > 1.5 * bw else 1.05
        if c_span < 72.0 or gx_gy < min_orient:
            continue
        if local_cons is not None and lock_frac < 0.35:
            continue

        stroke_sc, contrast_d = _compute_text_stroke_metrics(luma_u8, bx, by, bw, bh)
        if stroke_sc < 0.36 or contrast_d < 20.0:
            continue
        conf = (
            0.35 * min(1.0, stroke_sc / 0.75)
            + 0.30 * min(1.0, contrast_d / 55.0)
            + 0.20 * min(1.0, c_span / 120.0)
            + 0.15 * min(1.0, lock_frac / 0.80)
        )
        conf = float(max(0.0, min(0.92, conf)))
        if conf >= (0.68 if strict_static_mode else 0.60):
            candidates.append(
                {
                    "x": bx,
                    "y": by,
                    "w": bw,
                    "h": bh,
                    "confidence": conf,
                    "stroke_score": stroke_sc,
                    "peak_time": ref_t,
                    "source": "tier1_morph_stroke",
                }
            )

    return candidates


def _find_onnx_detectors() -> list[Path]:
    if not MODELS_DIR.is_dir():
        return []
    keywords = ("det", "ocr", "dbnet", "yolo", "watermark")
    found = []
    for p in sorted(MODELS_DIR.glob("*.onnx")):
        stem_low = p.stem.lower()
        if any(k in stem_low for k in keywords):
            found.append(p)
    return found


def _detect_tier2_onnx(
    frames_small: list[np.ndarray],
    timestamps: list[float],
    ref_idx: int,
    use_cuda: bool,
) -> tuple[list[dict[str, Any]], bool]:
    """
    Tầng 2 tùy chọn qua onnxruntime nếu thư mục models/ có tệp .onnx phát hiện chữ/logo.
    Trả về (ứng viên tọa độ frames_small, used_onnx).
    """
    model_paths = _find_onnx_detectors()
    if not model_paths or not frames_small:
        return [], False
    if importlib.util.find_spec("onnxruntime") is None:
        return [], False

    try:
        import onnxruntime as ort
    except Exception:
        return [], False

    avail_providers = set(ort.get_available_providers() or [])
    providers = []
    if use_cuda and "CUDAExecutionProvider" in avail_providers:
        providers.append("CUDAExecutionProvider")
    if "OpenVINOExecutionProvider" in avail_providers:
        providers.append("OpenVINOExecutionProvider")
    if "DmlExecutionProvider" in avail_providers:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")

    sample_indices = sorted(set([0, ref_idx, len(frames_small) // 2, len(frames_small) - 1]))
    used_any = False
    all_cands: list[dict[str, Any]] = []

    for mpath in model_paths[:2]:
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(mpath), sess_options=sess_opts, providers=providers)
            inp = sess.get_inputs()[0]
            shape = inp.shape
            if len(shape) != 4:
                continue
            in_h = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 640
            in_w = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else 640
            used_any = True

            for fi in sample_indices:
                img = frames_small[fi]
                ih, iw = img.shape[:2]
                t_sec = float(timestamps[fi]) if fi < len(timestamps) else 1.0
                rs = cv2.resize(img, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
                blob = (rs.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
                outs = sess.run(None, {inp.name: blob})
                if not outs:
                    continue
                out0 = np.asarray(outs[0], dtype=np.float32)

                # DBNet probability heatmap: (1, 1, H, W)
                if out0.ndim == 4 and out0.shape[1] == 1:
                    prob = out0[0, 0]
                    mask = (prob >= 0.32).astype(np.uint8) * 255
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for cnt in contours:
                        x, y, w, h = cv2.boundingRect(cnt)
                        if w < 8 or h < 6:
                            continue
                        sc = float(np.max(prob[y : y + h, x : x + w]))
                        all_cands.append(
                            {
                                "x": int(round(x * iw / in_w)),
                                "y": int(round(y * ih / in_h)),
                                "w": max(1, int(round(w * iw / in_w))),
                                "h": max(1, int(round(h * ih / in_h))),
                                "confidence": min(0.98, max(0.55, sc)),
                                "stroke_score": 0.7,
                                "peak_time": t_sec,
                                "source": f"onnx_{mpath.stem}",
                                "from_onnx": True,
                            }
                        )
                # YOLO output: (1, N, 5+C) hoặc (1, 4+C, N)
                elif out0.ndim == 3:
                    preds = out0[0]
                    if preds.shape[0] <= 20 and preds.shape[1] > preds.shape[0]:
                        preds = preds.T
                    if preds.shape[1] >= 5:
                        scores = np.max(preds[:, 4:], axis=1) if preds.shape[1] > 5 else preds[:, 4]
                        keep = scores >= 0.45
                        for row, sc in zip(preds[keep], scores[keep]):
                            cx, cy, bw, bh = row[0], row[1], row[2], row[3]
                            if cx <= 1.5 and cy <= 1.5 and bw <= 1.5 and bh <= 1.5:
                                cx, cy, bw, bh = cx * iw, cy * ih, bw * iw, bh * ih
                            else:
                                cx, cy, bw, bh = cx * iw / in_w, cy * ih / in_h, bw * iw / in_w, bh * ih / in_h
                            x0 = int(round(cx - 0.5 * bw))
                            y0 = int(round(cy - 0.5 * bh))
                            all_cands.append(
                                {
                                    "x": max(0, x0),
                                    "y": max(0, y0),
                                    "w": max(1, int(round(bw))),
                                    "h": max(1, int(round(bh))),
                                    "confidence": float(min(0.99, sc)),
                                    "stroke_score": 0.7,
                                    "peak_time": t_sec,
                                    "source": f"onnx_{mpath.stem}",
                                    "from_onnx": True,
                                }
                            )
        except Exception:
            continue

    return all_cands, used_any


def _box_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax0, ay0, ax1, ay1 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
    bx0, by0, bx1, by1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / float(max(1, union))


def _merge_and_filter_candidates(
    raw_cands: list[dict[str, Any]],
    aw: int,
    ah: int,
    width: int,
    height: int,
    max_boxes: int,
    crop_offset: tuple[int, int, int, int] | None = None,
    roi_clamp: tuple[int, int, int, int] | None = None,
) -> list[dict[str, Any]]:
    """
    Quy đổi ứng viên về tọa độ (width, height) gốc (có tính offset crop_offset và giới hạn roi_clamp nếu có),
    gom cụm ký tự cùng dòng, lọc diện tích/kích thước chuẩn và giữ tối đa max_boxes vùng tin cậy nhất.
    """
    if not raw_cands:
        return []

    cx0, cy0, crop_w, crop_h = crop_offset if crop_offset is not None else (0, 0, width, height)
    sx = crop_w / float(max(1, aw))
    sy = crop_h / float(max(1, ah))
    scaled: list[dict[str, Any]] = []
    for c in raw_cands:
        x0 = max(0, cx0 + int(math.floor(c["x"] * sx)))
        y0 = max(0, cy0 + int(math.floor(c["y"] * sy)))
        x1 = min(width, cx0 + int(math.ceil((c["x"] + c["w"]) * sx)))
        y1 = min(height, cy0 + int(math.ceil((c["y"] + c["h"]) * sy)))
        if roi_clamp is not None:
            rx0, ry0, rw_c, rh_c = roi_clamp
            rx1_c, ry1_c = rx0 + rw_c, ry0 + rh_c
            ix0, iy0 = max(x0, rx0), max(y0, ry0)
            ix1, iy1 = min(x1, rx1_c), min(y1, ry1_c)
            iw, ih = ix1 - ix0, iy1 - iy0
            if iw <= 0 or ih <= 0:
                continue
            # Loại bỏ các mảnh nhiễu chủ yếu nằm ở phần đệm rìa ngoài khung khoanh
            if (iw * ih) < 0.35 * max(1, (x1 - x0) * (y1 - y0)):
                continue
            x0, y0, x1, y1 = ix0, iy0, ix1, iy1
        bw, bh = x1 - x0, y1 - y0
        if bw <= 0 or bh <= 0:
            continue
        nc = dict(c)
        nc["x"], nc["y"], nc["w"], nc["h"] = x0, y0, bw, bh
        scaled.append(nc)

    multi_probe = roi_clamp is not None

    def _merge_pass(items: list[dict[str, Any]], cross_time: bool) -> list[dict[str, Any]]:
        """
        Gom các mảnh nằm sát nhau cùng hàng/cột hoặc chồng lấn.
        cross_time=True: các mảnh thuộc những mốc thời gian khác nhau -> chỉ gộp khi trùng vị trí thật (IoU cao),
        cộng dồn số mốc xuất hiện ("hits").
        """
        items = sorted(items, key=lambda b: b["confidence"], reverse=True)
        merged = True
        while merged:
            merged = False
            out_list: list[dict[str, Any]] = []
            used = [False] * len(items)
            for i in range(len(items)):
                if used[i]:
                    continue
                cur = dict(items[i])
                used[i] = True
                for j in range(i + 1, len(items)):
                    if used[j]:
                        continue
                    other = items[j]
                    iou = _box_iou(cur, other)
                    if cross_time:
                        # Trùng vị trí thật, hoặc mảnh nhỏ nằm gọn trong vùng đã lặp lại NHIỀU mốc hơn nó
                        # (mốc đó chỉ dò được một phần chữ). Mảng lớn ít lặp lại KHÔNG nuốt watermark lặp nhiều mốc.
                        small, big = (cur, other) if cur["w"] * cur["h"] <= other["w"] * other["h"] else (other, cur)
                        bx0 = max(small["x"], big["x"])
                        by0 = max(small["y"], big["y"])
                        bx1 = min(small["x"] + small["w"], big["x"] + big["w"])
                        by1 = min(small["y"] + small["h"], big["y"] + big["h"])
                        covered = max(0, bx1 - bx0) * max(0, by1 - by0) / float(max(1, small["w"] * small["h"]))
                        should_merge = iou >= 0.3 or (
                            covered >= 0.8 and int(big.get("hits", 1)) > int(small.get("hits", 1))
                        )
                    else:
                        iy0 = max(cur["y"], other["y"])
                        iy1 = min(cur["y"] + cur["h"], other["y"] + other["h"])
                        v_overlap = max(0, iy1 - iy0)
                        min_h = max(1, min(cur["h"], other["h"]))
                        max_h = max(cur["h"], other["h"])
                        gap_x = max(
                            0,
                            max(other["x"] - (cur["x"] + cur["w"]), cur["x"] - (other["x"] + other["w"])),
                        )
                        same_line = (
                            v_overlap >= 0.35 * min_h
                            and (max_h / float(min_h)) <= 2.4
                            and gap_x <= max(18, int(0.9 * max_h))
                        )
                        # Gom các mảnh chữ/logo xếp dọc cùng cột (ví dụ watermark xoay 90 độ)
                        ix0 = max(cur["x"], other["x"])
                        ix1 = min(cur["x"] + cur["w"], other["x"] + other["w"])
                        h_overlap = max(0, ix1 - ix0)
                        min_w = max(1, min(cur["w"], other["w"]))
                        max_w = max(cur["w"], other["w"])
                        gap_y = max(
                            0,
                            max(other["y"] - (cur["y"] + cur["h"]), cur["y"] - (other["y"] + other["h"])),
                        )
                        same_col = (
                            h_overlap >= 0.35 * min_w
                            and (max_w / float(min_w)) <= 2.5
                            and gap_y <= max(20, int(0.9 * max_w))
                        )
                        # Kiểm tra bao hàm một phần lớn
                        inter = h_overlap * v_overlap
                        min_area = max(1, min(cur["w"] * cur["h"], other["w"] * other["h"]))
                        contains = (inter / float(min_area)) >= 0.55
                        should_merge = iou >= 0.15 or contains or same_line or same_col

                    if should_merge:
                        nx0 = min(cur["x"], other["x"])
                        ny0 = min(cur["y"], other["y"])
                        nx1 = max(cur["x"] + cur["w"], other["x"] + other["w"])
                        ny1 = max(cur["y"] + cur["h"], other["y"] + other["h"])
                        cur_loose = bool(cur.get("loose", cur.get("source") == "tier1_temporal"))
                        other_loose = bool(other.get("loose", other.get("source") == "tier1_temporal"))
                        if multi_probe and cur_loose != other_loose:
                            # Hộp "temporal" thường lỏng (ôm cả nền quanh logo): giữ hình hộp chữ/logo chính xác.
                            precise = other if cur_loose else cur
                            nx0, ny0 = precise["x"], precise["y"]
                            nx1, ny1 = precise["x"] + precise["w"], precise["y"] + precise["h"]
                        if (nx1 - nx0) * (ny1 - ny0) <= 0.34 * width * height:
                            if multi_probe and cur_loose and not other_loose:
                                cur["peak_time"] = other["peak_time"]
                            elif other["confidence"] > cur["confidence"] and not (multi_probe and other_loose and not cur_loose):
                                cur["peak_time"] = other["peak_time"]
                            cur["loose"] = cur_loose and other_loose
                            cur["x"], cur["y"], cur["w"], cur["h"] = nx0, ny0, nx1 - nx0, ny1 - ny0
                            cur["confidence"] = max(cur["confidence"], other["confidence"])
                            cur["stroke_score"] = max(
                                cur.get("stroke_score", 0.0), other.get("stroke_score", 0.0)
                            )
                            cur["from_onnx"] = bool(cur.get("from_onnx") or other.get("from_onnx"))
                            if cross_time:
                                cur["members"] = list(cur.get("members", [])) + list(other.get("members", []))
                                cur["hits"] = int(cur.get("hits", 1)) + int(other.get("hits", 1))
                                cur["times"] = list(cur.get("times", [])) + list(other.get("times", []))
                            used[j] = True
                            merged = True
                out_list.append(cur)
            items = out_list
        return items

    if roi_clamp is None:
        scaled = _merge_pass(scaled, cross_time=False)
    else:
        # Vùng khoanh: các ứng viên đến từ nhiều mốc dọc video. Gộp mảnh trong từng mốc trước (cùng thời điểm),
        # rồi mới nối các mốc với nhau chỉ khi trùng vị trí -> watermark ở những giây khác nhau không bị
        # nhập thành một hộp khổng lồ, và watermark lặp lại nhiều mốc được ưu tiên ("hits").
        buckets: list[list[dict[str, Any]]] = []
        bucket_t = None
        for c in sorted(scaled, key=lambda b: float(b.get("peak_time", 0.0))):
            t = float(c.get("peak_time", 0.0))
            if bucket_t is None or t - bucket_t > 0.7:
                buckets.append([])
                bucket_t = t
            buckets[-1].append(c)
        per_time: list[dict[str, Any]] = []
        for bucket in buckets:
            bucket_times = sorted({round(float(b.get("peak_time", 0.0)), 3) for b in bucket})
            for c in _merge_pass(bucket, cross_time=False):
                c["hits"] = 1
                c["times"] = list(bucket_times)
                is_loose = bool(c.get("loose", c.get("source") == "tier1_temporal"))
                c["members"] = [(c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"], is_loose)]
                per_time.append(c)
        scaled = _merge_pass(per_time, cross_time=True)
        # Hình hộp cuối = trung vị tọa độ các mốc chính xác (>= 3 mốc), để một mốc dính thêm mảnh lạ
        # (ví dụ tai nghe cùng hàng chữ) không làm phình cả vùng. Icon cạnh chữ được nới thêm ở bước sau.
        for c in scaled:
            precise_m = [m for m in c.get("members", []) if not m[4]]
            if len(precise_m) >= 3:
                arr = np.asarray([m[:4] for m in precise_m], dtype=np.float64)
                mx0, my0, mx1, my1 = (int(round(v)) for v in np.median(arr, axis=0))
                if mx1 - mx0 > 4 and my1 - my0 > 4:
                    c["x"], c["y"], c["w"], c["h"] = mx0, my0, mx1 - mx0, my1 - my0

        # Mảng lớn ít lặp lại mà bao trọn một watermark lặp lại nhiều mốc là nền/nhiễu bao quanh -> bỏ.
        def _covered_frac(inner: dict[str, Any], outer: dict[str, Any]) -> float:
            ix = max(0, min(inner["x"] + inner["w"], outer["x"] + outer["w"]) - max(inner["x"], outer["x"]))
            iy = max(0, min(inner["y"] + inner["h"], outer["y"] + outer["h"]) - max(inner["y"], outer["y"]))
            return (ix * iy) / float(max(1, inner["w"] * inner["h"]))

        scaled = [
            b
            for b in scaled
            if not any(
                o is not b
                and int(o.get("hits", 1)) > int(b.get("hits", 1))
                and o["w"] * o["h"] < b["w"] * b["h"]
                and _covered_frac(o, b) >= 0.8
                for o in scaled
            )
        ]

    # Lọc nghiêm ngặt theo kích thước chuẩn + nới đệm 6px (bó trong roi_clamp nếu có)
    frame_area = float(width * height)
    # Quét toàn khung (roi_clamp = cả khung hình) vẫn giữ ngưỡng kích thước/vùng giữa nghiêm ngặt như cũ.
    whole_frame = roi_clamp is None or tuple(roi_clamp) == (0, 0, width, height)
    min_w_px = 20 if whole_frame else 14
    min_h_px = 12 if whole_frame else 10
    min_area_frac = 0.0008 if whole_frame else 0.0002
    pad_lo_x = roi_clamp[0] if roi_clamp is not None else 0
    pad_lo_y = roi_clamp[1] if roi_clamp is not None else 0
    pad_hi_x = (roi_clamp[0] + roi_clamp[2]) if roi_clamp is not None else width
    pad_hi_y = (roi_clamp[1] + roi_clamp[3]) if roi_clamp is not None else height
    final_list: list[dict[str, Any]] = []
    for b in scaled:
        if b["w"] < min_w_px or b["h"] < min_h_px:
            continue
        area = float(b["w"] * b["h"])
        if area < min_area_frac * frame_area or area > 0.32 * frame_area:
            continue
        if whole_frame:
            center_full = _is_center_box(b["x"], b["y"], b["w"], b["h"], width, height)
            if center_full and not b.get("from_onnx") and b["confidence"] < 0.68:
                continue

        pad = 6
        px0 = max(pad_lo_x, b["x"] - pad)
        py0 = max(pad_lo_y, b["y"] - pad)
        px1 = min(pad_hi_x, b["x"] + b["w"] + pad)
        py1 = min(pad_hi_y, b["y"] + b["h"] + pad)
        if px1 <= px0 or py1 <= py0:
            continue
        b["x"], b["y"], b["w"], b["h"] = px0, py0, px1 - px0, py1 - py0
        final_list.append(b)

    if roi_clamp is not None:
        # Ưu tiên nhẹ watermark lặp lại nhiều mốc; trừ điểm vừa phải mảng chạm mép khung hình (cây, đèn, viền
        # cảnh quay đứng yên). Không trừ quá mạnh vì watermark góc thường nằm sát mép.
        def _rank(item: dict[str, Any]) -> float:
            hits = max(1, int(item.get("hits", 1)))
            touches = (
                item["x"] <= 2
                or item["y"] <= 2
                or item["x"] + item["w"] >= width - 2
                or item["y"] + item["h"] >= height - 2
            )
            # Lặp lại nhiều mốc chỉ cộng nhẹ (tối đa +5%): ảnh/HUD tĩnh của cảnh quay cũng lặp lại,
            # còn watermark chỉ xuất hiện ở một đoạn ngắn (chữ mở đầu/kết thúc) vẫn phải lọt top để dò thời gian.
            score = float(item["confidence"]) * (0.95 + 0.0125 * min(hits, 4))
            if touches and not item.get("from_onnx"):
                score *= 0.85
            return score

        final_list.sort(key=_rank, reverse=True)
    else:
        final_list.sort(key=lambda item: item["confidence"], reverse=True)
    return final_list[: max(1, int(max_boxes))]


def _extend_with_persistent_bright(
    candidates: list[dict[str, Any]],
    frames_small: list[np.ndarray],
    timestamps: list[float],
    aw: int,
    ah: int,
    crop_rect: tuple[int, int, int, int],
    roi_rect: tuple[int, int, int, int],
) -> None:
    """
    Vùng khoanh: nới hộp để ôm trọn phần icon/logo đặc mà bộ dò chữ (MSER) bỏ sót, ví dụ icon cạnh chữ thương hiệu.
    Chỉ ghép những mảng sáng gần trắng xuất hiện ổn định ở MỌI mốc mà watermark có mặt (>= 2 mốc), nằm sát và cùng
    hàng với hộp. Nền video thay đổi theo thời gian nên không bị ghép nhầm. Sửa trực tiếp x/y/w/h trong candidates.
    """
    if not frames_small or not timestamps:
        return
    cx0, cy0, crop_w, crop_h = crop_rect
    sx = crop_w / float(max(1, aw))
    sy = crop_h / float(max(1, ah))
    rx0, ry0, rw_r, rh_r = roi_rect
    rx1, ry1 = rx0 + rw_r, ry0 + rh_r
    ts_arr = np.asarray(timestamps, dtype=np.float64)

    for c in candidates:
        frame_ids: list[int] = []
        for t in c.get("times", []) or []:
            k = int(np.argmin(np.abs(ts_arr - float(t))))
            if abs(ts_arr[k] - float(t)) <= 0.05 and k not in frame_ids:
                frame_ids.append(k)
        if len(frame_ids) < 2:
            continue

        bx0 = (c["x"] - cx0) / sx
        by0 = (c["y"] - cy0) / sy
        bx1 = (c["x"] + c["w"] - cx0) / sx
        by1 = (c["y"] + c["h"] - cy0) / sy
        bh = max(1.0, by1 - by0)
        wx0 = max(0, int(bx0 - 1.5 * bh))
        wx1 = min(aw, int(math.ceil(bx1 + 1.5 * bh)))
        wy0 = max(0, int(by0 - 0.5 * bh))
        wy1 = min(ah, int(math.ceil(by1 + 0.5 * bh)))
        if wx1 - wx0 < 4 or wy1 - wy0 < 4:
            continue

        stable = None
        for k in frame_ids:
            patch = frames_small[k][wy0:wy1, wx0:wx1]
            bright = patch.min(axis=2) >= 190
            stable = bright if stable is None else (stable & bright)
        if stable is None or not stable.any():
            continue

        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(stable.astype(np.uint8), connectivity=8)
        lx0, ly0, lx1, ly1 = bx0 - wx0, by0 - wy0, bx1 - wx0, by1 - wy0
        nx0, ny0, nx1, ny1 = lx0, ly0, lx1, ly1
        for lbl in range(1, n_lbl):
            sx0, sy0, sw, sh, area = (int(v) for v in stats[lbl])
            if area < max(4, int(0.02 * bh * bh)) or sh > 1.6 * bh:
                continue
            sx1, sy1 = sx0 + sw, sy0 + sh
            v_ov = max(0.0, min(sy1, ly1) - max(sy0, ly0))
            gap = max(0.0, max(sx0 - lx1, lx0 - sx1))
            if v_ov >= 0.5 * sh and gap <= 0.6 * bh:
                nx0, ny0 = min(nx0, sx0), min(ny0, sy0)
                nx1, ny1 = max(nx1, sx1), max(ny1, sy1)

        if (nx0, ny0, nx1, ny1) == (lx0, ly0, lx1, ly1):
            continue
        pad = 6
        fx0 = max(rx0, int(math.floor((nx0 + wx0) * sx)) + cx0 - pad)
        fy0 = max(ry0, int(math.floor((ny0 + wy0) * sy)) + cy0 - pad)
        fx1 = min(rx1, int(math.ceil((nx1 + wx0) * sx)) + cx0 + pad)
        fy1 = min(ry1, int(math.ceil((ny1 + wy0) * sy)) + cy0 + pad)
        fx0, fy0 = min(fx0, c["x"]), min(fy0, c["y"])
        fx1, fy1 = max(fx1, c["x"] + c["w"]), max(fy1, c["y"] + c["h"])
        c["x"], c["y"], c["w"], c["h"] = fx0, fy0, fx1 - fx0, fy1 - fy0


def _verify_overlay_vs_scene(
    candidates: list[dict[str, Any]],
    frames_small: list[np.ndarray],
    timestamps: list[float],
    aw: int,
    ah: int,
    crop_rect: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    """
    Phân biệt watermark (lớp phủ độc lập với cảnh) với vật đứng yên trong cảnh khi camera tĩnh (chậu cây, tranh...).
    Ý tưởng theo trung vị gradient (Dekel CVPR'17) + tương quan thời gian giữa ô và vành ngoài:
      - Lớp phủ: ruột ô giữ nguyên trong khi vành xung quanh đổi (xuyên cảnh/nền trôi), hoặc ô xuất hiện/biến mất
        trong khi vành xung quanh không đổi.
      - Vật trong cảnh: có mặt ở >= 3 mốc, luôn đi cùng vành xung quanh y hệt và chỉ biến mất khi vành cũng đổi -> bỏ.
      - Không đủ bằng chứng: giữ nhưng hạ độ tin cậy; riêng mảng chỉ thấy ở đúng 1 mốc thì bỏ nếu đã có lớp phủ xác nhận.
    Ứng viên từ ONNX không bị bỏ. Không bao giờ bỏ hết ứng viên.
    """
    n = len(frames_small)
    if n < 4 or not candidates or not timestamps:
        return candidates
    cx0, cy0, crop_w, crop_h = crop_rect
    sx = crop_w / float(max(1, aw))
    sy = crop_h / float(max(1, ah))
    ts_arr = np.asarray(timestamps, dtype=np.float64)

    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames_small]
    grads = [
        cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) for g in gray
    ]

    def _ncc(a: np.ndarray, b: np.ndarray) -> float:
        a = a - a.mean()
        b = b - b.mean()
        den = float(np.sqrt(float((a * a).sum()) * float((b * b).sum())))
        return float((a * b).sum()) / den if den > 1e-6 else 0.0

    def _ring_sim(a: np.ndarray, b: np.ndarray) -> float:
        if a.size == 0:
            return 1.0
        if float(a.std()) < 3.0 or float(b.std()) < 3.0:
            return 1.0 if abs(float(a.mean()) - float(b.mean())) < 6.0 else 0.0
        return _ncc(a, b)

    verdicts: list[str] = []
    for c in candidates:
        verdict = "unclear"
        try:
            x0 = max(0, int((c["x"] - cx0) / sx))
            y0 = max(0, int((c["y"] - cy0) / sy))
            x1 = min(aw, int(math.ceil((c["x"] + c["w"] - cx0) / sx)))
            y1 = min(ah, int(math.ceil((c["y"] + c["h"] - cy0) / sy)))
            ids = sorted(
                {
                    int(np.argmin(np.abs(ts_arr - float(t))))
                    for t in (c.get("times") or [c.get("peak_time", -1.0)])
                    if float(np.min(np.abs(ts_arr - float(t)))) <= 0.15
                }
            )
            if x1 - x0 >= 3 and y1 - y0 >= 3 and ids:
                tmpl = np.median(np.stack([grads[k][y0:y1, x0:x1] for k in ids]), axis=0)
                score = [_ncc(grads[k][y0:y1, x0:x1], tmpl) for k in range(n)]
                present = [k for k in range(n) if score[k] >= 0.55]
                absent = [k for k in range(n) if score[k] < 0.25]
                pad = max(3, int(0.5 * min(y1 - y0, x1 - x0)))
                rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
                rx1, ry1 = min(aw, x1 + pad), min(ah, y1 + pad)
                ring_mask = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
                ring_mask[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0] = False
                rings = {k: gray[k][ry0:ry1, rx0:rx1][ring_mask] for k in set(present) | set(absent)}
                strong = [k for k in present if score[k] >= 0.75]
                overlay = any(
                    _ring_sim(rings[i], rings[j]) < 0.8 for ii, i in enumerate(strong) for j in strong[ii + 1 :]
                ) or any(_ring_sim(rings[i], rings[j]) >= 0.9 for i in present for j in absent)
                # Vật trong cảnh: có mặt ở >= 3 mốc và biến mất đúng lúc vành xung quanh cũng đổi hẳn (đổi cảnh).
                # Video một cảnh tĩnh, logo hiện suốt thì không có bằng chứng này -> giữ ở mức "không rõ".
                vanished_with_scene = any(
                    _ring_sim(rings[i], rings[j]) < 0.5 for i in present for j in absent
                )
                if overlay:
                    verdict = "overlay"
                elif len(present) >= 3 and vanished_with_scene:
                    verdict = "scene"
                elif len(present) <= 1:
                    verdict = "single"
        except Exception:
            verdict = "unclear"
        verdicts.append(verdict)

    has_overlay = "overlay" in verdicts
    kept: list[dict[str, Any]] = []
    for c, v in zip(candidates, verdicts):
        # Vật trong cảnh luôn bỏ; mảng chỉ thấy ở đúng 1 mốc thì bỏ khi đã có watermark được xác nhận là lớp phủ.
        if not c.get("from_onnx") and (v == "scene" or (v == "single" and has_overlay)):
            continue
        if v == "single":
            v = "unclear"
        if v == "overlay":
            c["confidence"] = min(0.99, float(c.get("confidence", 0.0)) * 1.05)
        elif v == "unclear" and not c.get("from_onnx"):
            c["confidence"] = float(c.get("confidence", 0.0)) * 0.8
        kept.append(c)
    if not kept:
        best = max(candidates, key=lambda it: float(it.get("confidence", 0.0)))
        kept = [best]
    kept.sort(key=lambda it: -float(it.get("confidence", 0.0)))
    return kept


def _classify_kind_and_label(box: dict[str, Any], width: int, height: int) -> tuple[str, str]:
    x, y, w, h = box["x"], box["y"], box["w"], box["h"]
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    ar = w / float(max(1, h))
    is_text = (ar >= 3.2) or (box.get("stroke_score", 0.0) >= 0.45 and ar >= 2.1)
    kind = "text" if is_text else "logo"

    if cy <= 0.25 * height and cx <= 0.35 * width:
        loc = "góc trên-trái"
    elif cy <= 0.25 * height and cx >= 0.65 * width:
        loc = "góc trên-phải"
    elif cy >= 0.72 * height and cx <= 0.35 * width:
        loc = "góc dưới-trái"
    elif cy >= 0.72 * height and cx >= 0.65 * width:
        loc = "góc dưới-phải"
    elif cy >= 0.72 * height:
        loc = "vùng dưới"
    elif cy <= 0.25 * height:
        loc = "vùng trên"
    else:
        loc = "vùng giữa"

    prefix = "Chữ/Banner" if kind == "text" else "Logo"
    return kind, f"{prefix} {loc}"


def _refine_with_dynamic_tracker(
    video_path: Path,
    candidates: list[dict[str, Any]],
    width: int,
    height: int,
    fps: float,
    total_frames: int,
    duration_sec: float,
    ref_time: float,
    hw_profile: Any,
    roi_clamp: tuple[int, int, int, int] | None = None,
    time_ranges: list[tuple[int, int]] | None = None,
    save_track_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """
    Chạy dynamic_tracker trên tối đa 3 ứng viên hàng đầu khi --scope full để suy luận:
    - start_seconds, end_seconds và segments (từng đoạn xuất hiện).
    - is_dynamic & suggest_dynamic nếu nhảy góc hoặc trôi > 12px.
    - Lưu track_cache.json + .npz nếu save_track_path được chỉ định.
    """
    # Khi người dùng cần lưu track hoặc khoanh ROI: luôn quét trọn 100% thời lượng video (không cắt ở 6000 khung).
    if not candidates:
        return candidates, False, None
    if save_track_path is None and roi_clamp is None and total_frames > 3600:
        return candidates, False, None

    from dynamic_tracker import (
        extract_present_segments,
        save_track_cache,
        track_watermarks_across_video,
    )

    track_device = None
    if getattr(hw_profile, "use_cuda", False) and importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                track_device = torch.device("cuda")
        except Exception:
            track_device = None

    top_n = min(3, len(candidates))
    head = candidates[:top_n]
    tail = candidates[top_n:]

    # Gom các ứng viên có peak_time gần nhau để giảm số lượt giải mã
    groups: list[tuple[float, list[int]]] = []
    for idx, c in enumerate(head):
        pt = float(c.get("peak_time", 1.0))
        placed = False
        for g_idx, (g_t, g_members) in enumerate(groups):
            if abs(pt - g_t) <= 0.65:
                g_members.append(idx)
                placed = True
                break
        if not placed:
            groups.append((pt, [idx]))

    track_map: dict[int, Any] = {}
    pref_dec = getattr(hw_profile, "preferred_decoder", "pyav_auto")
    pref_frames = getattr(hw_profile, "prefetch_frames", None)

    n_groups = max(1, len(groups))
    for g_idx, (g_t, member_indices) in enumerate(groups):
        g_boxes = [
            [head[m]["x"], head[m]["y"], head[m]["w"], head[m]["h"]] for m in member_indices
        ]
        last_pct = [-1]

        def _on_track_progress(frac: float, f_idx: int, est_tot: int, _gi: int = g_idx) -> None:
            overall = (_gi + max(0.0, min(1.0, float(frac)))) / float(n_groups)
            pct = 20 + int(75 * overall)
            if pct != last_pct[0]:
                last_pct[0] = pct
                _emit_progress(
                    pct,
                    f"Đang quét tọa độ watermark toàn video ({f_idx}/{est_tot} khung)...",
                )

        try:
            g_ranges = time_ranges * len(g_boxes) if time_ranges is not None else None
            tr_list = track_watermarks_across_video(
                video_path=video_path,
                ref_time_sec=g_t,
                boxes=g_boxes,
                device=track_device,
                progress_cb=_on_track_progress,
                time_ranges=g_ranges,
                preferred_decoder=pref_dec,
                prefetch_frames=pref_frames,
            )
            for m, tr_res in zip(member_indices, tr_list):
                track_map[m] = tr_res
        except Exception:
            continue

    # Khử trùng nếu track của ứng viên chính đã nhảy tới đúng vị trí của ứng viên khác
    subsumed: set[int] = set()
    for i in range(top_n):
        if i in subsumed or i not in track_map:
            continue
        tr_i = track_map[i]
        if tr_i.jump_count <= 0:
            continue
        for j in range(top_n):
            if j == i or j in subsumed:
                continue
            cand_j = head[j]
            cx_j = cand_j["x"] + 0.5 * cand_j["w"]
            cy_j = cand_j["y"] + 0.5 * cand_j["h"]
            hits = 0
            for tr in tr_i.tracks:
                if not tr.present:
                    continue
                tx = tr.x + 0.5 * tr.w
                ty = tr.y + 0.5 * tr.h
                if abs(tx - cx_j) <= max(24.0, 0.5 * cand_j["w"]) and abs(ty - cy_j) <= max(
                    24.0, 0.5 * cand_j["h"]
                ):
                    hits += 1
            min_hits = 4
            if roi_clamp is not None and j in track_map:
                # Trong vùng khoanh: vài khung track nhảy nhầm không được loại một watermark khác
                # đã có track riêng ổn định (ví dụ 5/2976 khung trùng vs 2640 khung tự khớp).
                own_present = sum(1 for tr in track_map[j].tracks if tr.present)
                min_hits = max(min_hits, int(0.25 * own_present))
            if hits >= min_hits:
                subsumed.add(j)

    refined: list[dict[str, Any]] = []
    kept_track_results: list[Any] = []
    suggest_dynamic = False

    for i in range(top_n):
        if i in subsumed:
            continue
        cand = dict(head[i])
        tr_res = track_map.get(i)
        if tr_res is None:
            refined.append(cand)
            continue

        tracks = tr_res.tracks
        n_tr = len(tracks)
        if n_tr <= 0:
            refined.append(cand)
            continue

        if roi_clamp is not None and tuple(roi_clamp) != (0, 0, width, height):
            rx0_r, ry0_r, rw_r, rh_r = roi_clamp
            rx1_r, ry1_r = rx0_r + rw_r, ry0_r + rh_r
            present_indices = []
            for idx, tr in enumerate(tracks):
                if tr.present and (rx0_r <= (tr.x + 0.5 * tr.w) <= rx1_r) and (ry0_r <= (tr.y + 0.5 * tr.h) <= ry1_r):
                    present_indices.append(idx)
                elif tr.present:
                    tr.present = False
            tr_res.present_frames = len(present_indices)
            tr_res.jump_count = 0
        else:
            present_indices = [idx for idx, tr in enumerate(tracks) if tr.present]
        present_cnt = len(present_indices)
        min_present = max(2, min(n_tr, max(4, int(round(0.4 * max(1.0, fps))))))
        # Loại ứng viên giả nếu chỉ khớp lắt nhắt dưới 0.4s (trừ ONNX hoặc clip cực ngắn)
        if present_cnt < min_present and not cand.get("from_onnx"):
            continue

        present_ratio = present_cnt / float(max(1, n_tr))
        xs = [tracks[idx].x for idx in present_indices]
        ys = [tracks[idx].y for idx in present_indices]
        disp = max(max(xs) - min(xs), max(ys) - min(ys)) if present_cnt >= 2 else 0
        static_by_median = False
        if roi_clamp is not None and present_cnt >= 2 and disp > 12:
            # Track trượt nhầm vài khung (chuyển cảnh) không biến logo đứng yên thành "động":
            # nếu >= 90% khung nằm quanh vị trí trung vị thì coi là cố định và neo hộp tại đó.
            med_x = int(np.median(xs))
            med_y = int(np.median(ys))
            near_cnt = sum(1 for x_v, y_v in zip(xs, ys) if abs(x_v - med_x) <= 12 and abs(y_v - med_y) <= 12)
            if near_cnt >= 0.9 * present_cnt:
                disp = 0
                static_by_median = True
                cand["x"] = max(0, min(width - int(cand["w"]), med_x))
                cand["y"] = max(0, min(height - int(cand["h"]), med_y))
        in_roi_jump = (tr_res.jump_count > 0) if (roi_clamp is None or tuple(roi_clamp) == (0, 0, width, height)) else False
        if static_by_median:
            # Watermark nhảy góc thật chia vị trí ra nhiều góc, không thể >= 90% khung ở một chỗ.
            in_roi_jump = False
        is_dyn = bool(in_roi_jump or disp > 12)
        cand["is_dynamic"] = is_dyn
        if is_dyn:
            suggest_dynamic = True
            # Neo hộp động về đúng vị trí tại khung hình đang xem (--ref_time) để preview & dynamic_tracker khớp nhau
            ref_f = max(0, min(n_tr - 1, int(round(max(0.0, float(ref_time)) * max(1.0, fps)))))
            nearest_f = min(present_indices, key=lambda idx: abs(idx - ref_f))
            tr_ref = tracks[nearest_f]
            cand["x"] = max(0, min(width - tr_ref.w, int(tr_ref.x)))
            cand["y"] = max(0, min(height - tr_ref.h, int(tr_ref.y)))
            cand["w"] = int(tr_ref.w)
            cand["h"] = int(tr_ref.h)

        segments = extract_present_segments(tracks, fps, duration_sec)
        cand["segments"] = segments

        first_f = present_indices[0]
        last_f = present_indices[-1]
        if len(segments) <= 1 and (
            present_ratio >= 0.90 or (first_f <= 2 and last_f >= n_tr - 3 and present_ratio >= 0.85)
        ):
            cand["start_seconds"] = None
            cand["end_seconds"] = None
        elif segments:
            cand["start_seconds"] = segments[0][0]
            cand["end_seconds"] = segments[-1][1]
        else:
            cand["start_seconds"] = None
            cand["end_seconds"] = None

        refined.append(cand)
        kept_track_results.append(tr_res)

    # Trong vùng khoanh, ứng viên ngoài top đầu chưa được tracker xác nhận sẽ bị áp lên cả video
    # (không có khoảng giây) -> dễ xóa nhầm nội dung; chỉ giữ chúng khi quét toàn khung.
    if roi_clamp is None or tuple(roi_clamp) == (0, 0, width, height):
        for c in tail:
            refined.append(dict(c))

    saved_track_file: str | None = None
    if save_track_path is not None and kept_track_results:
        try:
            saved_p = save_track_cache(
                cache_path=save_track_path,
                video_path=video_path,
                width=width,
                height=height,
                fps=fps,
                total_frames=total_frames,
                duration_sec=duration_sec,
                track_results=kept_track_results,
            )
            saved_track_file = str(saved_p)
        except Exception:
            saved_track_file = None

    return refined, suggest_dynamic, saved_track_file


def _fmt_sec(sec: float) -> str:
    sec_i = max(0, int(round(sec)))
    return f"{sec_i // 60:02d}:{sec_i % 60:02d}"


def auto_detect_watermarks(
    video_path: str | Path,
    ref_time: float = 1.0,
    scope: str = "full",
    perf_profile: str = "auto",
    max_boxes: int = 6,
    roi_box: list[int] | tuple[int, int, int, int] | None = None,
    time_range: list[float] | tuple[float, float] | None = None,
    save_track: str | Path | None = None,
) -> dict[str, Any]:
    """Chạy tự động nhận diện vùng watermark/chữ trên video (toàn khung hoặc trong roi_box) và trả về dict JSON chuẩn hợp đồng."""
    vpath = Path(video_path).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp video: {vpath}")

    scope = "frame" if str(scope or "").strip().lower() == "frame" else "full"
    perf_profile = (perf_profile or "auto").strip().lower()
    if perf_profile not in ("auto", "eco", "max"):
        perf_profile = "auto"
    max_boxes = max(1, min(6, int(max_boxes or 6)))

    from run_propainter_compat import get_hardware_profile

    hw_profile = get_hardware_profile(perf_profile=perf_profile, probe_ffmpeg_codecs=False)
    total_frames, width, height, fps, duration_sec = _probe_video_meta(vpath)
    if width <= 0 or height <= 0:
        raise ValueError(f"Không xác định được kích thước khung hình video: {vpath}")

    roi_rect: tuple[int, int, int, int] | None = None
    crop_rect: tuple[int, int, int, int] | None = None
    if roi_box is not None and len(roi_box) == 4:
        rx, ry, rw_in, rh_in = (int(roi_box[0]), int(roi_box[1]), int(roi_box[2]), int(roi_box[3]))
        if rw_in > 4 and rh_in > 4:
            rx0 = max(0, min(width - 2, rx))
            ry0 = max(0, min(height - 2, ry))
            rx1 = max(rx0 + 2, min(width, rx0 + rw_in))
            ry1 = max(ry0 + 2, min(height, ry0 + rh_in))
            roi_w, roi_h = rx1 - rx0, ry1 - ry0
            if roi_w > 4 and roi_h > 4:
                roi_rect = (rx0, ry0, roi_w, roi_h)
                # Mở thêm viền ngữ cảnh xung quanh vùng khoanh để Tầng 1 tính được chuyển động nền và edge_std
                ring_x = min(24, max(12, int(round(0.12 * roi_w))))
                ring_y = min(24, max(12, int(round(0.12 * roi_h))))
                cx0 = max(0, rx0 - ring_x)
                cy0 = max(0, ry0 - ring_y)
                cx1 = min(width, rx1 + ring_x)
                cy1 = min(height, ry1 + ring_y)
                crop_rect = (cx0, cy0, cx1 - cx0, cy1 - cy0)

    in_roi_mode = roi_rect is not None
    # Quét toàn video (có hoặc không khoanh vùng): lấy mẫu chữ/logo ở nhiều mốc và gộp theo thời gian,
    # để watermark xuất hiện ở những đoạn khác nhau (chữ mở đầu, logo về sau...) đều được tìm ra.
    multi_probe = in_roi_mode or scope == "full"
    merge_roi = roi_rect if roi_rect is not None else ((0, 0, width, height) if multi_probe else None)
    merge_crop = crop_rect if crop_rect is not None else (0, 0, width, height)
    _emit_progress(5, "Đang lấy mẫu khung hình để nhận diện vùng watermark...")

    frames_small, timestamps, ref_idx, aw, ah, _ = _sample_frames_for_detection(
        video_path=vpath,
        scope=scope,
        ref_time=ref_time,
        perf_profile=perf_profile,
        total_frames=total_frames,
        width=width,
        height=height,
        fps=fps,
        duration_sec=duration_sec,
        crop_rect=crop_rect,
    )

    raw_cands: list[dict[str, Any]] = []
    backend = "tier1_temporal_edge" if scope == "full" else "tier1_frame_stroke"
    if in_roi_mode:
        backend = f"{backend}_roi"

    if frames_small:
        if scope == "frame":
            raw_cands.extend(
                _detect_tier1_single_frame_text(
                    frames_small,
                    timestamps,
                    ref_idx,
                    aw,
                    ah,
                    strict_static_mode=False,
                    roi_mode=in_roi_mode,
                )
            )
        else:
            temp_cands, median_bg_motion = _detect_tier1_temporal(
                frames_small, timestamps, aw, ah, roi_mode=in_roi_mode
            )
            raw_cands.extend(temp_cands)
            if median_bg_motion < 0.8 or multi_probe:
                # Video gần như tĩnh hoặc người dùng đã khoanh vùng (luôn quét kỹ dù Tầng 1 đã có vài mảnh nhiễu ở viền):
                # quét nhiều mốc dọc video (không chỉ 1 khung ref_idx có thể đang trống) để bắt đúng đoạn có watermark.
                probe_indices = [ref_idx]
                if multi_probe and len(frames_small) > 3:
                    extra_picks = np.linspace(0, len(frames_small) - 1, min(8, len(frames_small)), dtype=int).tolist()
                    for p_idx in extra_picks:
                        if p_idx not in probe_indices:
                            probe_indices.append(p_idx)
                for p_idx in probe_indices:
                    raw_cands.extend(
                        _detect_tier1_single_frame_text(
                            frames_small,
                            timestamps,
                            p_idx,
                            aw,
                            ah,
                            strict_static_mode=True,
                            roi_mode=in_roi_mode,
                        )
                    )

        if multi_probe and any(c.get("source") != "tier1_temporal" for c in raw_cands):
            # Trong vùng khoanh trên video có chuyển động, mảng "temporal" nét yếu thường là nhiễu nền;
            # khi đã có chữ/logo rõ ràng từ quét từng khung thì bỏ chúng để không nuốt mất watermark thật.
            raw_cands = [
                c
                for c in raw_cands
                if c.get("source") != "tier1_temporal" or float(c.get("stroke_score", 0.0)) >= 0.6
            ]

        onnx_cands, used_onnx = _detect_tier2_onnx(
            frames_small, timestamps, ref_idx, use_cuda=bool(getattr(hw_profile, "use_cuda", False))
        )
        if onnx_cands:
            raw_cands.extend(onnx_cands)
        if used_onnx:
            backend = f"{backend}+onnx"
    else:
        used_onnx = False

    candidates = _merge_and_filter_candidates(
        raw_cands,
        aw,
        ah,
        width,
        height,
        max_boxes=max_boxes,
        crop_offset=crop_rect,
        roi_clamp=merge_roi,
    )

    if multi_probe and merge_roi is not None and candidates:
        _extend_with_persistent_bright(candidates, frames_small, timestamps, aw, ah, merge_crop, merge_roi)
        candidates = _verify_overlay_vs_scene(candidates, frames_small, timestamps, aw, ah, merge_crop)

    track_frame_ranges: list[tuple[int, int]] | None = None
    if time_range is not None and len(time_range) == 2 and total_frames > 0 and fps > 0:
        s_t, e_t = float(time_range[0]), float(time_range[1])
        if s_t >= 0.0 or e_t >= 0.0:
            sf = max(0, int(math.floor(max(0.0, s_t) * fps))) if s_t >= 0.0 else 0
            ef = min(total_frames, int(math.ceil(e_t * fps))) if e_t >= 0.0 else total_frames
            if ef > sf:
                track_frame_ranges = [(sf, ef)]

    suggest_dynamic = False
    track_file_out: str | None = None
    if scope == "full" and candidates:
        _emit_progress(18, "Đang quét toàn bộ thời lượng video để lưu tọa độ watermark...")
        candidates, suggest_dynamic, track_file_out = _refine_with_dynamic_tracker(
            video_path=vpath,
            candidates=candidates,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_sec=duration_sec,
            ref_time=ref_time,
            hw_profile=hw_profile,
            roi_clamp=merge_roi,
            time_ranges=track_frame_ranges,
            save_track_path=save_track,
        )
        if roi_rect is not None:
            # Đảm bảo vị trí hộp động (hoặc mọi hộp sau tracker) vẫn nằm gọn trong vùng khoanh
            rx0, ry0, rw_r, rh_r = roi_rect
            rx1_r, ry1_r = rx0 + rw_r, ry0 + rh_r
            kept_roi: list[dict[str, Any]] = []
            for c in candidates:
                ix0 = max(rx0, int(c["x"]))
                iy0 = max(ry0, int(c["y"]))
                ix1 = min(rx1_r, int(c["x"]) + int(c["w"]))
                iy1 = min(ry1_r, int(c["y"]) + int(c["h"]))
                if ix1 - ix0 >= 8 and iy1 - iy0 >= 6:
                    c["x"], c["y"], c["w"], c["h"] = ix0, iy0, ix1 - ix0, iy1 - iy0
                    kept_roi.append(c)
            candidates = kept_roi
    else:
        for c in candidates:
            c["start_seconds"] = None
            c["end_seconds"] = None
            c["is_dynamic"] = False

    regions_out: list[dict[str, Any]] = []
    for c in candidates[:max_boxes]:
        kind, label = _classify_kind_and_label(c, width, height)
        s_sec = c.get("start_seconds")
        e_sec = c.get("end_seconds")
        if scope == "frame":
            s_sec = None
            e_sec = None
        regions_out.append(
            {
                "x": int(c["x"]),
                "y": int(c["y"]),
                "w": int(c["w"]),
                "h": int(c["h"]),
                "start_seconds": float(s_sec) if s_sec is not None else None,
                "end_seconds": float(e_sec) if e_sec is not None else None,
                "segments": c.get("segments") if scope != "frame" else None,
                "is_dynamic": bool(c.get("is_dynamic", False)),
                "confidence": round(float(c["confidence"]), 3),
                "kind": kind,
                "label": label,
            }
        )

    if not regions_out:
        if in_roi_mode:
            summary_text = (
                "Không phát hiện watermark nổi bật bên trong vùng bạn đã khoanh — "
                "thử mở rộng nhẹ vùng khoanh hoặc bật 'Chỉ quét tại khung hình đang xem'."
            )
        else:
            summary_text = (
                "Không phát hiện watermark nổi bật — bạn có thể thử bật 'Chỉ quét tại khung hình đang xem' "
                "hoặc tự khoanh thủ công."
            )
    else:
        timed_parts = [
            f"{_fmt_sec(r['start_seconds'])}–{_fmt_sec(r['end_seconds'])}"
            for r in regions_out
            if r["start_seconds"] is not None and r["end_seconds"] is not None
        ]
        seg_counts = sum(len(r["segments"]) for r in regions_out if isinstance(r.get("segments"), list))
        time_note = f" ({seg_counts} đoạn · {', '.join(timed_parts[:2])})" if seg_counts > 1 and timed_parts else (
            f" (khoảng {', '.join(timed_parts[:2])})" if timed_parts else ""
        )
        mode_note = "Chuyển động" if suggest_dynamic else "Cố định"
        scope_label = "trong khung đã khoanh" if in_roi_mode else "watermark"
        cache_note = " · Đã lưu tọa độ theo giây" if track_file_out else ""
        summary_text = f"Tìm thấy {len(regions_out)} vùng {scope_label}{time_note} · Đề xuất: {mode_note}{cache_note}"

    return {
        "width": int(width),
        "height": int(height),
        "fps": round(float(fps), 4),
        "total_frames": int(total_frames),
        "duration": round(float(duration_sec), 3),
        "scope": scope,
        "roi_box": list(roi_rect) if roi_rect is not None else None,
        "track_file": track_file_out,
        "backend": backend,
        "used_onnx": bool(used_onnx),
        "summary_text": summary_text,
        "suggest_dynamic": bool(suggest_dynamic),
        "regions": regions_out,
    }


def _friendly_error_message(exc: BaseException, video_path: str) -> str:
    """Đổi lỗi kỹ thuật (PyAV/OpenCV/hệ điều hành) thành một dòng tiếng Việt; chỉ nêu tên tệp, không lộ đường dẫn."""
    name = Path(str(video_path)).name or "video"
    if isinstance(exc, FileNotFoundError):
        return f"Không tìm thấy tệp video “{name}”. Tệp có thể đã bị xoá, đổi tên hoặc ổ đĩa đã bị tháo."
    if isinstance(exc, PermissionError):
        return f"Không có quyền đọc tệp video “{name}”. Tệp có thể đang bị chương trình khác khoá."
    if isinstance(exc, MemoryError):
        return "Không đủ bộ nhớ để phân tích video. Hãy đóng bớt ứng dụng hoặc chọn mức phân tải Tiết kiệm."
    # PyAV mới dùng av.error.FFmpegError, bản cũ dùng av.AVError.
    av_bases = tuple(
        cls
        for cls in (getattr(getattr(av, "error", None), "FFmpegError", None), getattr(av, "AVError", None))
        if isinstance(cls, type)
    )
    if av_bases and isinstance(exc, av_bases):
        return (
            f"Không đọc được video “{name}”: tệp bị hỏng, tải chưa xong hoặc dùng codec không được hỗ trợ. "
            "Hãy thử mở bằng trình phát khác hoặc chuyển đổi sang MP4 (H.264)."
        )
    if isinstance(exc, (StopIteration, IndexError, ValueError, ZeroDivisionError)):
        return f"Video “{name}” không có khung hình đọc được để phân tích (có thể quá ngắn hoặc bị hỏng)."
    return f"Tự nhận diện gặp lỗi không mong muốn ({type(exc).__name__}). Hãy thử lại hoặc khoanh vùng thủ công."


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tự động nhận diện vùng watermark/chữ trên video cho LunaMedia."
    )
    parser.add_argument("--video", required=True, help="Đường dẫn tới tệp video đầu vào.")
    parser.add_argument(
        "--ref_time",
        type=float,
        default=1.0,
        help="Mốc thời gian tham chiếu (giây) đang xem trên giao diện.",
    )
    parser.add_argument(
        "--scope",
        choices=["full", "frame"],
        default="full",
        help="Phạm vi quét: full (toàn video) hoặc frame (khung hình đang xem).",
    )
    parser.add_argument(
        "--perf_profile",
        choices=["auto", "eco", "max"],
        default="auto",
        help="Mức phân tải phần cứng.",
    )
    parser.add_argument(
        "--max_boxes",
        type=int,
        default=6,
        help="Số vùng tối đa trả về (mặc định 6).",
    )
    parser.add_argument(
        "--roi_box",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Chỉ nhận diện bên trong vùng khoanh (X, Y, W, H theo pixel khung hình gốc).",
    )
    parser.add_argument(
        "--time_range",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        default=None,
        help="Giới hạn quét theo khoảng giây START END (< 0 = không giới hạn).",
    )
    parser.add_argument(
        "--save_track",
        default=None,
        help="Đường dẫn tệp JSON lưu tọa độ watermark theo từng khung hình.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Xuất đúng 1 dòng JSON UTF-8 hợp lệ ra stdout.",
    )
    args = parser.parse_args(argv)

    try:
        result = auto_detect_watermarks(
            video_path=args.video,
            ref_time=args.ref_time,
            scope=args.scope,
            perf_profile=args.perf_profile,
            max_boxes=args.max_boxes,
            roi_box=args.roi_box,
            time_range=args.time_range,
            save_track=args.save_track,
        )
    except Exception as exc:  # noqa: BLE001 - chuyển mọi lỗi thành 1 dòng thông báo dễ hiểu cho giao diện
        print(_friendly_error_message(exc, args.video), file=sys.stderr, flush=True)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False), flush=True)
    else:
        print(result["summary_text"], flush=True)
        for idx, reg in enumerate(result["regions"], start=1):
            print(
                f"  #{idx}: [{reg['x']}, {reg['y']}, {reg['w']}, {reg['h']}] "
                f"conf={reg['confidence']:.2f} dyn={reg['is_dynamic']} "
                f"t=({reg['start_seconds']}, {reg['end_seconds']}) {reg['label']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
