import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WM_DIR = REPO_ROOT / "tools" / "watermark_remover"
if str(WM_DIR) not in sys.path:
    sys.path.insert(0, str(WM_DIR))

import hardware_profiler as hp


class HardwareProfilerTests(unittest.TestCase):
    """TC-19 & TC-20: Phân hạng phần cứng 5 cấp (Tier 0..4), eco/auto/max và CLI --json."""

    def test_classify_all_five_tiers_and_sm_rules(self):
        # Tier 0: laptop yếu 4T / 8GB / không GPU -> fast
        t0 = hp.classify_hardware_tier(4, 8.0, 2.0, False, 0.0, 0.0, 0, 0)
        self.assertEqual(t0["tier"], 0)
        self.assertEqual(t0["recommended_mode"], "fast")
        self.assertFalse(t0["use_fp16"])
        self.assertEqual(t0["cuda_streams"], 0)

        # Tier 1: CPU đa nhân 12T / 16GB không CUDA -> balanced (OpenVINO / DirectML)
        t1_ov = hp.classify_hardware_tier(12, 16.0, 10.0, False, 0.0, 0.0, 0, 0, has_openvino=True)
        self.assertEqual(t1_ov["tier"], 1)
        self.assertEqual(t1_ov["recommended_mode"], "balanced")
        self.assertEqual(t1_ov["balanced_backend"], "openvino")

        t1_dml = hp.classify_hardware_tier(8, 16.0, 10.0, False, 0.0, 0.0, 0, 0, has_dml=True)
        self.assertEqual(t1_dml["tier"], 1)
        self.assertEqual(t1_dml["balanced_backend"], "dml")

        # Tier 2: GTX 1060 6GB (SM 6.1) bắt buộc giữ FP32 (use_fp16=False)
        t2_pascal = hp.classify_hardware_tier(8, 16.0, 10.0, True, 6.0, 5.2, 6, 1)
        self.assertEqual(t2_pascal["tier"], 2)
        self.assertFalse(t2_pascal["use_fp16"])
        self.assertFalse(t2_pascal["use_tf32"])
        self.assertEqual(t2_pascal["cuda_streams"], 1)

        # Tier 2: RTX 2060 (SM 7.5) bật FP16, tắt TF32
        t2_turing = hp.classify_hardware_tier(8, 16.0, 10.0, True, 6.0, 5.2, 7, 5)
        self.assertEqual(t2_turing["tier"], 2)
        self.assertTrue(t2_turing["use_fp16"])
        self.assertFalse(t2_turing["use_tf32"])

        # Tier 3: RTX 3050 8GB (SM 8.6) -> FP16 + TF32 + 2 CUDA Streams + Hybrid
        t3 = hp.classify_hardware_tier(12, 31.8, 22.0, True, 8.0, 7.1, 8, 6)
        self.assertEqual(t3["tier"], 3)
        self.assertTrue(t3["use_fp16"])
        self.assertTrue(t3["use_tf32"])
        self.assertEqual(t3["cuda_streams"], 2)
        self.assertTrue(t3["hybrid_cpu_gpu_enabled"])

        # Tier 4: RTX 4090 24GB (SM 8.9) -> 3 CUDA Streams
        t4 = hp.classify_hardware_tier(24, 64.0, 48.0, True, 24.0, 22.0, 8, 9)
        self.assertEqual(t4["tier"], 4)
        self.assertTrue(t4["use_fp16"])
        self.assertTrue(t4["use_tf32"])
        self.assertEqual(t4["cuda_streams"], 3)
        self.assertGreaterEqual(t4["default_chunk_size"], 90)

        # Máy mạnh đang mở game: RTX 4080 16GB chỉ còn 5GB trống -> tự hạ xuống Tier 2
        t_busy = hp.classify_hardware_tier(16, 32.0, 20.0, True, 16.0, 5.0, 8, 9)
        self.assertEqual(t_busy["tier"], 2)
        self.assertTrue(len(t_busy["warnings"]) >= 1)

    def test_perf_profiles_eco_auto_max(self):
        t_auto = hp.classify_hardware_tier(12, 31.8, 22.0, True, 8.0, 7.1, 8, 6, perf_profile="auto")
        t_eco = hp.classify_hardware_tier(12, 31.8, 22.0, True, 8.0, 7.1, 8, 6, perf_profile="eco")
        t_max = hp.classify_hardware_tier(12, 31.8, 22.0, True, 8.0, 7.1, 8, 6, perf_profile="max")

        self.assertEqual(t_eco["tier"], t_auto["tier"] - 1)
        self.assertLessEqual(t_eco["cpu_workers"], 6)
        self.assertLessEqual(t_eco["ram_ring_budget_bytes"], 2 * 1024 ** 3)
        self.assertLessEqual(t_eco["cuda_streams"], 1)
        self.assertFalse(t_eco["hybrid_cpu_gpu_enabled"])

        self.assertEqual(t_max["tier"], t_auto["tier"])
        self.assertGreater(t_max["chunk_queue_depth"], t_auto["chunk_queue_depth"])
        self.assertLessEqual(t_max["cpu_workers"], 10)  # Chừa ít nhất 2 luồng cho Windows

    def test_cli_json_single_line_utf8(self):
        script = str(WM_DIR / "hardware_profiler.py")
        required_keys = {
            "tier",
            "tier_label",
            "perf_profile",
            "summary_text",
            "recommended_mode",
            "gpu_name",
            "cpu_threads",
            "total_ram_gb",
            "avail_ram_gb",
            "encoder_label",
            "cuda_streams",
            "hybrid_cpu_gpu_enabled",
            "warnings",
        }
        for prof_mode in ("auto", "eco", "max"):
            res = subprocess.run(
                [sys.executable, script, "--json", "--perf_profile", prof_mode, "--no_codec_probe"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1, f"Mong đợi đúng 1 dòng JSON, nhận được: {res.stdout}")
            data = json.loads(lines[0])
            self.assertTrue(required_keys.issubset(data.keys()))
            self.assertEqual(data["perf_profile"], prof_mode)
            self.assertIn(data["tier"], (0, 1, 2, 3, 4))
            self.assertIn(data["recommended_mode"], ("fast", "balanced", "ai"))


if __name__ == "__main__":
    unittest.main()
