import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import av
import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WM_DIR = REPO_ROOT / "tools" / "watermark_remover"
if str(WM_DIR) not in sys.path:
    sys.path.insert(0, str(WM_DIR))

from dynamic_tracker import FrameTrack, WatermarkTrackResult, save_track_cache


def _create_synthetic_logo_video(path: Path, width: int = 640, height: int = 360, n_frames: int = 60, fps: int = 30) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        yy, xx = np.mgrid[0:height, 0:width]
        for i in range(n_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = np.clip(95 + (np.sin((xx + i * 5) * 0.04) * 30), 20, 220).astype(np.uint8)
            img[:, :, 1] = np.clip(125 + (np.cos((yy + i * 4) * 0.04) * 30), 20, 220).astype(np.uint8)
            img[:, :, 2] = 150
            if 10 <= i < 50:
                cv2.rectangle(img, (440, 24), (590, 74), (15, 15, 15), -1)
                cv2.putText(img, "LUNA", (455, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            av_fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(av_fr):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _decode_all_rgb(video_path: Path) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(str(video_path)) as container:
        vs = next(s for s in container.streams if s.type == "video")
        for fr in container.decode(vs):
            frames.append(fr.to_ndarray(format="rgb24"))
    return frames


class WatermarkPipelineTests(unittest.TestCase):
    """TC-30, TC-31, TC-32: clean_watermark.py --mode fast/balanced với --track_json & total_present==0."""

    def test_fast_and_balanced_with_track_json_and_zero_present(self):
        clean_cli = str(WM_DIR / "clean_watermark.py")
        width, height, fps, n_frames = 640, 360, 30, 60
        box = (440, 24, 150, 50)

        with tempfile.TemporaryDirectory(prefix="lm_pipe_test_") as td:
            td_p = Path(td)
            src_mp4 = td_p / "input.mp4"
            _create_synthetic_logo_video(src_mp4, width=width, height=height, n_frames=n_frames, fps=fps)

            # Xây track_cache.json có logo ở khung 10..49
            src_frames = _decode_all_rgb(src_mp4)
            tracks = [
                FrameTrack(x=box[0], y=box[1], w=box[2], h=box[3], present=(10 <= i < 50), score=0.95)
                for i in range(n_frames)
            ]
            # Lấy patch mẫu đã căn chỉnh từ khung có logo
            pad = 16
            x0, y0 = box[0] - pad, box[1] - pad
            x1, y1 = box[0] + box[2] + pad, box[1] + box[3] + pad
            samples = np.stack([src_frames[i][y0:y1, x0:x1].astype(np.float32) for i in range(12, 44, 2)], axis=0)
            tr_res = WatermarkTrackResult(
                box_index=0,
                ref_box=box,
                tracks=tracks,
                aligned_samples=samples,
                ring_pad=pad,
                present_frames=40,
                jump_count=0,
                moving_frames=0,
            )
            track_json = td_p / "track_cache.json"
            save_track_cache(track_json, src_mp4, width, height, fps, n_frames, n_frames / fps, [tr_res])

            # TC-30: --mode fast --tracking dynamic --track_json
            out_fast = td_p / "out_fast.mp4"
            r_fast = subprocess.run(
                [
                    sys.executable,
                    clean_cli,
                    "--video",
                    str(src_mp4),
                    "--output",
                    str(out_fast),
                    "--mode",
                    "fast",
                    "--tracking",
                    "dynamic",
                    "--box",
                    str(box[0]),
                    str(box[1]),
                    str(box[2]),
                    str(box[3]),
                    "--track_json",
                    str(track_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_fast.returncode, 0, r_fast.stdout + r_fast.stderr)
            self.assertIn("bỏ qua bước dò lại", r_fast.stdout, r_fast.stdout)
            self.assertNotIn("Đang dò vị trí watermark động", r_fast.stdout)
            fast_frames = _decode_all_rgb(out_fast)
            self.assertEqual(len(fast_frames), n_frames)
            self.assertEqual(fast_frames[0].shape, (height, width, 3))

            # TC-31: --mode balanced --tracking dynamic --track_json -> 0.000% NaN, không tạo khối đen bệt trong ROI
            out_bal = td_p / "out_balanced.mp4"
            r_bal = subprocess.run(
                [
                    sys.executable,
                    clean_cli,
                    "--video",
                    str(src_mp4),
                    "--output",
                    str(out_bal),
                    "--mode",
                    "balanced",
                    "--tracking",
                    "dynamic",
                    "--box",
                    str(box[0]),
                    str(box[1]),
                    str(box[2]),
                    str(box[3]),
                    "--track_json",
                    str(track_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_bal.returncode, 0, r_bal.stdout + r_bal.stderr)
            bal_frames = _decode_all_rgb(out_bal)
            self.assertEqual(len(bal_frames), n_frames)
            bal_arr = np.stack(bal_frames, axis=0)
            self.assertEqual(float(np.mean(~np.isfinite(bal_arr))), 0.0)
            roi_patch = bal_arr[15:45, box[1] : box[1] + box[3], box[0] : box[0] + box[2], :]
            black_pct = float(np.mean(np.all(roi_patch < 12, axis=-1)))
            self.assertLess(black_pct, 0.02, f"Phát hiện khối đen trong ROI balanced: {black_pct:.4f}")

            # TC-32: total_present == 0 -> sao chép nguyên gốc nhanh không lỗi
            zero_tracks = [
                FrameTrack(x=box[0], y=box[1], w=box[2], h=box[3], present=False, score=0.0)
                for _ in range(n_frames)
            ]
            tr_zero = WatermarkTrackResult(
                box_index=0,
                ref_box=box,
                tracks=zero_tracks,
                aligned_samples=np.zeros((0, box[3] + 2 * pad, box[2] + 2 * pad, 3), dtype=np.float32),
                ring_pad=pad,
                present_frames=0,
                jump_count=0,
                moving_frames=0,
            )
            zero_json = td_p / "track_zero.json"
            save_track_cache(zero_json, src_mp4, width, height, fps, n_frames, n_frames / fps, [tr_zero])

            out_zero = td_p / "out_zero.mp4"
            r_zero = subprocess.run(
                [
                    sys.executable,
                    clean_cli,
                    "--video",
                    str(src_mp4),
                    "--output",
                    str(out_zero),
                    "--mode",
                    "balanced",
                    "--tracking",
                    "dynamic",
                    "--box",
                    str(box[0]),
                    str(box[1]),
                    str(box[2]),
                    str(box[3]),
                    "--track_json",
                    str(zero_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_zero.returncode, 0, r_zero.stdout + r_zero.stderr)
            self.assertIn("Không phát hiện watermark", r_zero.stdout, r_zero.stdout)
            zero_frames = _decode_all_rgb(out_zero)
            self.assertEqual(len(zero_frames), n_frames)


if __name__ == "__main__":
    unittest.main()
