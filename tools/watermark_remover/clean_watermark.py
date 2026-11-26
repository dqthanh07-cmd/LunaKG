"""
Pipeline tự động hóa xóa Watermark / Logo 2.0 (Alpha-Aware & Contour-Guided ProPainter 2.0):
- Hỗ trợ 2 chế độ:
  * --mode fast (Siêu Tốc 2.0): Auto-Silhouette Mask + Inverse Alpha Pre-Clean + OpenCV TELEA (radius=3)
    chỉ trên lõi dư của viền logo, xuất H.264 + giữ nguyên âm thanh gốc lossless (-c:a copy) trong vài giây.
  * --mode ai (AI 2.0): Auto-Silhouette Mask + Inverse Alpha Pre-Clean + Shot-Aware Scene-Cut Chunking
    + ProPainter FP16 trên GPU CUDA (RTX 3050) + hòa trộn viền mềm 3px + giữ nguyên âm thanh gốc (-c:a copy).
- Tự động tìm thư mục ProPainter dùng chung và xác minh tính toàn vẹn của cả 3 tệp trọng số (.pth) khi chạy AI.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from run_propainter_compat import (
    get_hardware_profile,
    log_hardware_profile,
    probe_video,
    report_progress,
    run_fast_contour_removal,
    run_roi_chunked_inpainting,
)
from setup_propainter import ensure_propainter_ready, resolve_propainter_dir

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
PROPAINTER_DIR = resolve_propainter_dir(BASE_DIR)
INFERENCE_SCRIPT = PROPAINTER_DIR / "inference_propainter.py"
INFERENCE_RUNNER = BASE_DIR / "run_propainter_compat.py"


def log(msg):
    # flush ngay: khi stdout là pipe (LunaMedia đọc log), Python mặc định gom bộ đệm
    # và giao diện sẽ không thấy bước nào cho tới khi tiến trình kết thúc.
    print(f"[ProPainter Pipeline] {msg}", flush=True)


def run_cmd(cmd, check=True):
    log(f"Chạy lệnh: {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        log(f"LỖI (Exit Code {result.returncode}):")
        if result.stderr:
            print(result.stderr, flush=True)
        raise RuntimeError(f"Lệnh thất bại: {cmd[0]}")
    return result


def get_video_info(video_path):
    """Lấy thông tin kích thước W, H của video bằng PyAV hoặc ffprobe."""
    try:
        _, width, height, _ = probe_video(video_path)
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    res = run_cmd(cmd)
    data = json.loads(res.stdout)
    stream = data["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])
    return width, height


def resolve_target_box(width, height, box=None, corner="top-right", margin=15, corner_w=180, corner_h=60):
    """Tính tọa độ hộp (x, y, w, h) của watermark từ --box hoặc --corner."""
    if box is not None:
        x, y, w, h = [int(v) for v in box]
    else:
        w = corner_w
        h = corner_h
        if corner == "top-right":
            x = width - w - margin
            y = margin
        elif corner == "top-left":
            x = margin
            y = margin
        elif corner == "bottom-right":
            x = width - w - margin
            y = height - h - margin
        elif corner == "bottom-left":
            x = margin
            y = height - h - margin
        else:
            x = width - w - margin
            y = margin

    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    w = max(1, min(width - x, w))
    h = max(1, min(height - y, h))
    return [x, y, w, h]


def generate_watermark_mask(
    width,
    height,
    output_mask_path,
    box=None,
    corner="top-right",
    margin=15,
    corner_w=180,
    corner_h=60,
):
    """
    Tạo tệp ảnh Mask nhị phân (Đen = vùng giữ nguyên, Trắng = vùng logo cần xóa).
    """
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)

    x, y, w, h = resolve_target_box(
        width, height, box=box, corner=corner, margin=margin, corner_w=corner_w, corner_h=corner_h
    )
    draw.rectangle([x, y, x + w, y + h], fill=255)
    if box:
        log(f"Đã tạo mask theo tọa độ chỉ định: X={x}, Y={y}, W={w}, H={h}")
    else:
        log(
            f"Đã tạo mask tự động tại góc '{corner}': [{x}, {y}, {x + w}, {y + h}] "
            f"trên khung hình {width}x{height}"
        )

    img.save(str(output_mask_path))
    return output_mask_path


def extract_original_audio(video_path, output_audio_path):
    """Trích xuất luồng âm thanh gốc mà không encode lại (-c:a copy)."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-c:a",
        "copy",
        str(output_audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and output_audio_path.exists() and output_audio_path.stat().st_size > 0:
        log(f"Trích xuất âm thanh gốc thành công: {output_audio_path.name}")
        return True
    else:
        log("Video không có luồng âm thanh hoặc không trích xuất được. Sẽ xuất video không âm thanh.")
        return False


def remux_audio_and_video(inpainted_video, original_audio, final_output):
    """Ghép luồng video đã xóa watermark với luồng âm thanh gốc."""
    final_output = Path(final_output)
    final_output.parent.mkdir(parents=True, exist_ok=True)

    if original_audio and original_audio.exists() and original_audio.stat().st_size > 0:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(inpainted_video),
            "-i",
            str(original_audio),
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-shortest",
            str(final_output),
        ]
        run_cmd(cmd)
    else:
        shutil.copy2(inpainted_video, final_output)

    log(f"Xuất file hoàn tất: {final_output}")


def resolve_target_boxes_and_ranges(
    width,
    height,
    boxes=None,
    time_ranges=None,
    corner="top-right",
    margin=15,
    corner_w=180,
    corner_h=60,
):
    """
    Chuẩn hóa song song danh sách hộp watermark [(x, y, w, h), ...] và khoảng giây [(start, end), ...]:
    - Sentinel < 0 (ví dụ -1.0) nghĩa là không giới hạn đầu/cuối.
    - Thiếu --time_range mặc định (-1.0, -1.0) (Toàn video).
    - Chỉ loại trùng khi trùng cả tọa độ lẫn khoảng thời gian (cho phép cùng vị trí ở 2 khoảng giây khác nhau).
    """
    import math

    raw_list = []
    if boxes is not None:
        if (
            isinstance(boxes, (list, tuple))
            and len(boxes) == 4
            and all(isinstance(v, (int, float)) for v in boxes)
        ):
            raw_list = [boxes]
        else:
            raw_list = list(boxes)

    if not raw_list:
        raw_list = [
            resolve_target_box(
                width, height, box=None, corner=corner, margin=margin, corner_w=corner_w, corner_h=corner_h
            )
        ]

    raw_ranges = list(time_ranges) if time_ranges is not None else []
    resolved_boxes = []
    resolved_ranges = []
    seen = set()

    for idx, b in enumerate(raw_list):
        clamped = resolve_target_box(
            width, height, box=b, corner=corner, margin=margin, corner_w=corner_w, corner_h=corner_h
        )
        if idx < len(raw_ranges) and raw_ranges[idx] is not None:
            s_raw, e_raw = float(raw_ranges[idx][0]), float(raw_ranges[idx][1])
            if not math.isfinite(s_raw) or not math.isfinite(e_raw):
                raise ValueError(f"Khoảng thời gian vùng #{idx + 1} không hợp lệ.")
            s_val = -1.0 if s_raw < 0.0 else s_raw
            e_val = -1.0 if e_raw < 0.0 else e_raw
            s_eff = 0.0 if s_val < 0.0 else s_val
            if e_val >= 0.0 and e_val <= s_eff:
                raise ValueError(
                    f"Khoảng thời gian vùng #{idx + 1} không hợp lệ: giây kết thúc ({e_val:.2f}s) "
                    f"phải lớn hơn giây bắt đầu ({s_eff:.2f}s)."
                )
        else:
            s_val, e_val = -1.0, -1.0

        key = (tuple(clamped), round(s_val, 4), round(e_val, 4))
        if key not in seen:
            seen.add(key)
            resolved_boxes.append(clamped)
            resolved_ranges.append([s_val, e_val])

    return resolved_boxes, resolved_ranges


def resolve_target_boxes(width, height, boxes=None, corner="top-right", margin=15, corner_w=180, corner_h=60):
    """Tương thích ngược: trả về danh sách hộp watermark đã chuẩn hóa."""
    resolved_boxes, _ = resolve_target_boxes_and_ranges(
        width, height, boxes=boxes, time_ranges=None, corner=corner, margin=margin, corner_w=corner_w, corner_h=corner_h
    )
    return resolved_boxes


def process_video_watermark_removal(
    video_file,
    output_file=None,
    box=None,
    boxes=None,
    time_ranges=None,
    corner="top-right",
    mask_file=None,
    sub_stride=0,
    mode="ai",
    tracking="static",
    ref_time=1.0,
    perf_profile="auto",
    track_json=None,
):
    global PROPAINTER_DIR, INFERENCE_SCRIPT
    input_path = Path(video_file).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file video: {input_path}")

    mode = (mode or "ai").strip().lower()
    if mode not in ("ai", "balanced", "fast"):
        raise ValueError(f"Chế độ xử lý không hợp lệ: {mode} (hỗ trợ: ai, balanced, fast)")

    tracking = (tracking or "static").strip().lower()
    if tracking not in ("static", "dynamic"):
        raise ValueError(f"Chế độ theo dõi không hợp lệ: {tracking} (hỗ trợ: static, dynamic)")

    perf_profile = (perf_profile or "auto").strip().lower()
    if perf_profile not in ("auto", "eco", "max"):
        perf_profile = "auto"

    ref_time_sec = max(0.0, float(ref_time if ref_time is not None else 1.0))

    # Kiểm tra sớm tính hợp lệ của --time_range trước khi nạp mô hình AI nặng
    if time_ranges is not None:
        import math

        for idx, tr in enumerate(time_ranges):
            if tr is None or len(tr) != 2:
                raise ValueError(f"Tham số --time_range vùng #{idx + 1} phải gồm đúng 2 giá trị START END.")
            s_raw, e_raw = float(tr[0]), float(tr[1])
            if not math.isfinite(s_raw) or not math.isfinite(e_raw):
                raise ValueError(f"Khoảng thời gian vùng #{idx + 1} không hợp lệ.")
            s_eff = 0.0 if s_raw < 0.0 else s_raw
            if e_raw >= 0.0 and e_raw <= s_eff:
                raise ValueError(
                    f"Khoảng thời gian vùng #{idx + 1} không hợp lệ: giây kết thúc ({e_raw:.2f}s) "
                    f"phải lớn hơn giây bắt đầu ({s_eff:.2f}s)."
                )

    hw_profile = get_hardware_profile(perf_profile=perf_profile)
    log_hardware_profile(hw_profile)

    if mode == "ai":
        report_progress(
            0,
            f"AI 3.0 ({hw_profile.tier_label}): Đang kiểm tra môi trường GPU và tệp trọng số ProPainter...",
        )
        PROPAINTER_DIR = ensure_propainter_ready(BASE_DIR)
        INFERENCE_SCRIPT = PROPAINTER_DIR / "inference_propainter.py"
        if not INFERENCE_SCRIPT.exists():
            raise FileNotFoundError(
                f"Không tìm thấy mã inference ProPainter sau khi thiết lập: {INFERENCE_SCRIPT}"
            )
    elif mode == "balanced":
        report_progress(
            0,
            f"Cân Bằng 3.5 ({hw_profile.tier_label}): Đang khởi tạo bộ phân tải lai CPU + GPU...",
        )
    else:
        report_progress(
            0,
            f"Siêu Tốc 3.0 ({hw_profile.tier_label}): Đang khởi tạo Smart Contour & Khử Alpha...",
        )

    if output_file:
        final_output = Path(output_file).resolve()
    else:
        final_output = input_path.parent / f"{input_path.stem}_clean{input_path.suffix}"

    final_output.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f"lunamedia_wm3_{input_path.stem}_"))

    try:
        width, height = get_video_info(input_path)
        log(
            f"Kích thước video gốc: {width} x {height} "
            f"(chế độ: {mode}, theo dõi: {tracking}, mức phân tải: {perf_profile})"
        )

        # 1. Trích xuất âm thanh gốc (Lossless)
        report_progress(1, "Đang trích xuất luồng âm thanh gốc (Lossless)...")
        temp_audio = temp_dir / "temp_audio.m4a"
        has_audio = extract_original_audio(input_path, temp_audio)

        # 2. Xác định danh sách hộp watermark, khoảng thời gian và tệp mask tùy chỉnh
        box_input = boxes if boxes is not None else box
        target_boxes = None
        target_time_ranges = None
        custom_mask_path = None
        if mask_file and Path(mask_file).exists():
            custom_mask_path = Path(mask_file).resolve()
            log(f"Sử dụng tệp mask do người dùng cung cấp: {custom_mask_path}")
            if box_input is not None:
                target_boxes, target_time_ranges = resolve_target_boxes_and_ranges(
                    width, height, boxes=box_input, time_ranges=time_ranges, corner=corner
                )
        else:
            target_boxes, target_time_ranges = resolve_target_boxes_and_ranges(
                width, height, boxes=box_input, time_ranges=time_ranges, corner=corner
            )
            desc_parts = []
            for b, tr in zip(target_boxes, target_time_ranges):
                if tr[0] < 0.0 and tr[1] < 0.0:
                    tr_txt = ""
                else:
                    s_t = f"{tr[0]:.2f}s" if tr[0] >= 0.0 else "đầu"
                    e_t = f"{tr[1]:.2f}s" if tr[1] >= 0.0 else "hết"
                    tr_txt = f" @{s_t}-{e_t}"
                desc_parts.append(f"[X={b[0]}, Y={b[1]}, W={b[2]}, H={b[3]}{tr_txt}]")
            log(
                f"Vùng chọn watermark ({len(target_boxes)} vùng): {', '.join(desc_parts)} "
                f"(tracking={tracking}, ref_time={ref_time_sec:.2f}s)"
            )

        primary_box = target_boxes[0] if target_boxes else None
        temp_inpainted_video = temp_dir / "inpaint_out.mp4"

        # 3. Thực thi theo chế độ đã chọn
        if mode == "fast":
            log(
                f"Bắt đầu chạy Chế độ Siêu Tốc ({tracking}, {len(target_boxes or [])} vùng)..."
            )
            run_fast_contour_removal(
                video_path=input_path,
                output_video_path=temp_inpainted_video,
                box=primary_box,
                boxes=target_boxes,
                time_ranges=target_time_ranges,
                mask_path=custom_mask_path,
                auto_silhouette=(custom_mask_path is None),
                tracking=tracking,
                ref_time=ref_time_sec,
                hw_profile=hw_profile,
                perf_profile=perf_profile,
                track_json=track_json,
            )
        elif mode == "balanced":
            log(
                f"Bắt đầu chạy Chế độ Cân Bằng 3.5 ({tracking}, {len(target_boxes or [])} vùng)..."
            )
            try:
                from balanced_inpainter import run_balanced_hybrid_removal
            except ImportError as exc:
                raise RuntimeError(
                    f"Không tìm thấy mô-đun chế độ Cân Bằng (balanced_inpainter.py): {exc}"
                ) from exc

            run_balanced_hybrid_removal(
                video_path=input_path,
                output_video_path=temp_inpainted_video,
                box=primary_box,
                boxes=target_boxes,
                time_ranges=target_time_ranges,
                mask_path=custom_mask_path,
                auto_silhouette=(custom_mask_path is None),
                tracking=tracking,
                ref_time=ref_time_sec,
                hw_profile=hw_profile,
                perf_profile=perf_profile,
                track_json=track_json,
            )
        else:
            log(
                f"Bắt đầu chạy Chế độ AI ProPainter ({tracking}, {len(target_boxes or [])} vùng)..."
            )
            chunk_size = int(sub_stride) if (sub_stride and int(sub_stride) >= 80) else None
            run_roi_chunked_inpainting(
                video_path=input_path,
                output_video_path=temp_inpainted_video,
                propainter_dir=PROPAINTER_DIR,
                box=primary_box,
                boxes=target_boxes,
                time_ranges=target_time_ranges,
                mask_path=custom_mask_path,
                chunk_size=chunk_size,
                auto_silhouette=(custom_mask_path is None),
                tracking=tracking,
                ref_time=ref_time_sec,
                hw_profile=hw_profile,
                perf_profile=perf_profile,
                track_json=track_json,
            )

        if not temp_inpainted_video.exists() or temp_inpainted_video.stat().st_size == 0:
            raise FileNotFoundError("Không tìm thấy kết quả video xuất ra từ bộ xóa watermark!")

        # 4. Ghép lại âm thanh gốc vào video sạch
        report_progress(98, "Đang đóng gói video hoàn chỉnh với âm thanh gốc...")
        remux_audio_and_video(
            temp_inpainted_video, temp_audio if has_audio else None, final_output
        )
        report_progress(99, "Đã hoàn tất xuất tệp video xóa watermark!")
        print("=" * 60, flush=True)
        log(f"XONG! Video sạch đã được xuất thành công tại: {final_output}")
        print("=" * 60, flush=True)
        return final_output

    finally:
        if temp_dir.exists():
            try:
                shutil.rmtree(temp_dir)
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="LunaMedia Watermark Remover 3.5 Pipeline")
    parser.add_argument(
        "--video",
        "-v",
        required=True,
        help="Đường dẫn tới file video đầu vào (.mp4, .mkv, .avi...)",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Đường dẫn file video đầu ra (mặc định: [tên_gốc]_clean.mp4)",
    )
    parser.add_argument(
        "--mode",
        choices=["ai", "balanced", "fast"],
        default="ai",
        help="Chế độ xử lý: 'ai' (ProPainter), 'balanced' (Cân Bằng 3.5 lai CPU+GPU), hoặc 'fast' (Siêu Tốc)",
    )
    parser.add_argument(
        "--perf_profile",
        choices=["auto", "eco", "max"],
        default="auto",
        help="Mức phân tải tài nguyên: 'auto' (tự động), 'eco' (êm máy), 'max' (tối đa tốc độ)",
    )
    parser.add_argument(
        "--tracking",
        choices=["static", "dynamic"],
        default="static",
        help="Kiểu watermark: 'static' (cố định) hoặc 'dynamic' (nhảy góc / trôi / ẩn-hiện)",
    )
    parser.add_argument(
        "--ref_time",
        type=float,
        default=1.0,
        help="Mốc thời gian (giây) của khung hình mẫu nơi người dùng khoanh vùng watermark (mặc định: 1.0)",
    )
    parser.add_argument(
        "--corner",
        "-c",
        choices=["top-right", "top-left", "bottom-right", "bottom-left"],
        default="top-right",
        help="Vị trí góc đặt watermark (mặc định: top-right)",
    )
    parser.add_argument(
        "--box",
        "-b",
        action="append",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="Tọa độ ô chữ nhật bao quanh watermark: X Y W H (có thể truyền nhiều lần cho nhiều logo)",
    )
    parser.add_argument(
        "--time_range",
        action="append",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="Khoảng giây áp dụng tương ứng từng --box: START END (< 0 nghĩa là không giới hạn đầu/cuối)",
    )
    parser.add_argument(
        "--mask",
        "-m",
        help="Đường dẫn tới file mask nhị phân (ảnh)",
    )
    parser.add_argument(
        "--sub_stride",
        type=int,
        default=100,
        help="Độ dài mỗi đoạn (chunk) xử lý để tối ưu bộ nhớ VRAM (mặc định: 100 trên GPU)",
    )
    parser.add_argument(
        "--track_json",
        default=None,
        help="Đường dẫn tệp JSON tọa độ watermark theo thời gian đã quét sẵn.",
    )

    args = parser.parse_args()
    process_video_watermark_removal(
        video_file=args.video,
        output_file=args.output,
        boxes=args.box,
        time_ranges=args.time_range,
        corner=args.corner,
        mask_file=args.mask,
        sub_stride=args.sub_stride,
        mode=args.mode,
        tracking=args.tracking,
        ref_time=args.ref_time,
        perf_profile=args.perf_profile,
        track_json=args.track_json,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"LỖI AI: {exc}")
        sys.exit(1)
