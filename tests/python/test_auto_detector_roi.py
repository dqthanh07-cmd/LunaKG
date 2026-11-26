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

from auto_detector import auto_detect_watermarks
from dynamic_tracker import load_track_cache


def _write_rgb_mp4(path: Path, frames: list[np.ndarray], fps: int = 25) -> None:
    h, w = frames[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for rgb in frames:
            av_fr = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(av_fr):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _make_moving_bg(w: int, h: int, idx: int, base_bright: int = 75, amp: int = 35) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    wave_r = (np.sin((xx + idx * 14) * 0.035) * amp + base_bright).clip(10, 235)
    wave_g = (np.cos((yy + idx * 11) * 0.04) * amp + base_bright + 10).clip(10, 235)
    wave_b = (np.sin((xx - yy + idx * 9) * 0.03) * amp + base_bright + 20).clip(10, 235)
    img[:, :, 0] = wave_r.astype(np.uint8)
    img[:, :, 1] = wave_g.astype(np.uint8)
    img[:, :, 2] = wave_b.astype(np.uint8)
    return img


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = max(1, aw * ah + bw * bh - inter)
    return float(inter) / float(union)


class AutoDetectorRoiTests(unittest.TestCase):
    """TC-23..TC-28: Kiểm thử auto_detector.py với --roi_box, chữ dọc 90°, chuyển cảnh & --save_track."""

    def test_full_vs_roi_box_and_clean_roi(self):
        # TC-23 & TC-24: Logo góc trên-phải + chữ giữa; --roi_box quanh logo giữa bỏ qua góc; vùng sạch -> []
        w, h, fps, n_frames = 960, 540, 25, 75
        corner_gt = (770, 26, 150, 44)
        center_gt = (360, 230, 230, 54)

        frames = []
        for i in range(n_frames):
            img = _make_moving_bg(w, h, i, base_bright=60, amp=35)
            cv2.rectangle(img, (775, 30), (915, 66), (25, 25, 25), -1)
            cv2.putText(img, "CORNER", (782, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            cv2.rectangle(img, (365, 236), (585, 278), (20, 20, 20), -1)
            cv2.putText(img, "CENTER WM", (375, 266), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
            frames.append(img)

        with tempfile.TemporaryDirectory(prefix="lm_tc23_") as td:
            vpath = Path(td) / "corner_center.mp4"
            _write_rgb_mp4(vpath, frames, fps=fps)

            res_full = auto_detect_watermarks(vpath, ref_time=1.0, scope="full")
            self.assertGreaterEqual(len(res_full["regions"]), 1, res_full)
            has_any_logo = any(
                _box_iou((r["x"], r["y"], r["w"], r["h"]), corner_gt) > 0.2
                or _box_iou((r["x"], r["y"], r["w"], r["h"]), center_gt) > 0.2
                for r in res_full["regions"]
            )
            self.assertTrue(has_any_logo, res_full["regions"])

            roi_center = (310, 195, 340, 130)
            res_roi = auto_detect_watermarks(vpath, ref_time=1.0, scope="full", roi_box=roi_center)
            self.assertGreaterEqual(len(res_roi["regions"]), 1, res_roi)
            for reg in res_roi["regions"]:
                self.assertGreaterEqual(reg["x"], roi_center[0])
                self.assertGreaterEqual(reg["y"], roi_center[1])
                self.assertLessEqual(reg["x"] + reg["w"], roi_center[0] + roi_center[2])
                self.assertLessEqual(reg["y"] + reg["h"], roi_center[1] + roi_center[3])
                self.assertLess(_box_iou((reg["x"], reg["y"], reg["w"], reg["h"]), corner_gt), 0.01)

            # Khoanh vào vùng nền sạch dưới-trái -> phải trả []
            clean_roi = (30, 360, 220, 120)
            res_clean = auto_detect_watermarks(vpath, ref_time=1.0, scope="full", roi_box=clean_roi)
            self.assertEqual(res_clean["regions"], [], res_clean)

    def test_vertical_90deg_text_and_semi_transparent_scene_cut(self):
        # TC-25 & TC-26: Chữ xoay dọc 90° trong ROI + logo bán trong suốt qua chuyển cảnh tối -> sáng
        w, h, fps, n_frames = 960, 540, 25, 80

        # Tạo patch chữ dọc xoay 90 độ
        txt_canvas = np.zeros((70, 260, 3), dtype=np.uint8)
        cv2.putText(txt_canvas, "VERTICAL", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3)
        vert_mask = cv2.rotate(txt_canvas, cv2.ROTATE_90_CLOCKWISE)  # shape (260, 70, 3)
        vh, vw = vert_mask.shape[:2]
        vx0, vy0 = 70, 120
        alpha_v = (vert_mask.astype(np.float32) / 255.0) * 0.90

        # Logo bán trong suốt qua cảnh chuyển gắt (tối -> sáng) ở góc trên-phải
        semi_patch = np.zeros((56, 176, 3), dtype=np.uint8)
        cv2.putText(semi_patch, "OPUS", (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        alpha_s = (semi_patch.astype(np.float32) / 255.0) * 0.60
        sx0, sy0 = 730, 32

        frames = []
        for i in range(n_frames):
            if i < 40:
                img = _make_moving_bg(w, h, i, base_bright=35, amp=20)  # cảnh tối
            else:
                img = _make_moving_bg(w, h, i, base_bright=175, amp=28)  # cảnh sáng gắt

            # Đóng dấu chữ dọc
            sub_v = img[vy0 : vy0 + vh, vx0 : vx0 + vw].astype(np.float32)
            img[vy0 : vy0 + vh, vx0 : vx0 + vw] = np.clip(
                sub_v * (1.0 - alpha_v) + 255.0 * alpha_v, 0, 255
            ).astype(np.uint8)

            # Đóng dấu logo bán trong suốt
            sub_s = img[sy0 : sy0 + 56, sx0 : sx0 + 176].astype(np.float32)
            img[sy0 : sy0 + 56, sx0 : sx0 + 176] = np.clip(
                sub_s * (1.0 - alpha_s) + 255.0 * alpha_s, 0, 255
            ).astype(np.uint8)
            frames.append(img)

        with tempfile.TemporaryDirectory(prefix="lm_tc25_") as td:
            vpath = Path(td) / "vert_semicut.mp4"
            _write_rgb_mp4(vpath, frames, fps=fps)

            # Kiểm tra chữ dọc 90 độ
            roi_vert = (35, 90, 145, 320)
            res_v = auto_detect_watermarks(vpath, ref_time=0.8, scope="full", roi_box=roi_vert)
            self.assertGreaterEqual(len(res_v["regions"]), 1, res_v)
            best_v = res_v["regions"][0]
            self.assertGreater(best_v["h"], best_v["w"], f"Chữ dọc phải có h > w: {best_v}")
            self.assertGreater(_box_iou((best_v["x"], best_v["y"], best_v["w"], best_v["h"]), (vx0, vy0, vw, vh)), 0.25)

            # Kiểm tra logo bán trong suốt qua chuyển cảnh gắt
            roi_semi = (690, 10, 245, 105)
            res_s = auto_detect_watermarks(vpath, ref_time=1.0, scope="full", roi_box=roi_semi)
            self.assertGreaterEqual(len(res_s["regions"]), 1, res_s)
            best_s = res_s["regions"][0]
            self.assertGreater(_box_iou((best_s["x"], best_s["y"], best_s["w"], best_s["h"]), (sx0, sy0, 176, 56)), 0.20)

    def test_two_segments_and_save_track_cache(self):
        # TC-27 & TC-28: Logo 2 đoạn (0.4–1.8s và 3.0–4.4s) + dịch vị trí + --save_track
        w, h, fps, n_frames = 960, 540, 25, 125  # 5.0s
        frames = []
        for i in range(n_frames):
            img = _make_moving_bg(w, h, i, base_bright=70, amp=35)
            if 10 <= i < 45:
                # Đoạn 1: 0.4s - 1.8s tại (700, 40)
                cv2.rectangle(img, (700, 40), (880, 90), (20, 20, 20), -1)
                cv2.putText(img, "LUNA2", (715, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            elif 75 <= i < 110:
                # Đoạn 2: 3.0s - 4.4s dịch xuống (700, 420)
                cv2.rectangle(img, (700, 420), (880, 470), (20, 20, 20), -1)
                cv2.putText(img, "LUNA2", (715, 455), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            frames.append(img)

        with tempfile.TemporaryDirectory(prefix="lm_tc27_") as td:
            td_p = Path(td)
            vpath = td_p / "two_segs.mp4"
            track_json = td_p / "track_cache.json"
            _write_rgb_mp4(vpath, frames, fps=fps)

            res = auto_detect_watermarks(
                vpath,
                ref_time=1.0,
                scope="full",
                save_track=track_json,
            )
            self.assertTrue(track_json.is_file(), "Phải tạo tệp track_cache.json")
            self.assertGreaterEqual(len(res["regions"]), 1, res)
            reg0 = res["regions"][0]
            self.assertIsInstance(reg0.get("segments"), list)
            self.assertEqual(len(reg0["segments"]), 2, f"Mong đợi 2 đoạn xuất hiện, nhận: {reg0['segments']}")

            payload, tr_results = load_track_cache(track_json)
            self.assertEqual(len(tr_results), len(payload["regions"]))
            self.assertGreaterEqual(len(tr_results), 1)
            self.assertEqual(len(tr_results[0].tracks), n_frames)
            self.assertTrue(payload["regions"][0]["samples_key"].startswith("samples_"))
            if payload.get("samples_file"):
                self.assertTrue(track_json.with_name(payload["samples_file"]).is_file())
                self.assertGreater(tr_results[0].aligned_samples.size, 0)


if __name__ == "__main__":
    unittest.main()
