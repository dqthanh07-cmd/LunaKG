import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
VS_DIR = REPO_ROOT / "tools" / "voice_studio"
if str(VS_DIR) not in sys.path:
    sys.path.insert(0, str(VS_DIR))

import piper_backend
import video_dubber as vd


class VoiceStudioTests(unittest.TestCase):
    """TC-34..TC-39: voice_cli.py --check_env, Profile CRUD, path traversal, video_dubber.py & lỗi graceful."""

    def test_check_env_single_line_json(self):
        cli = str(VS_DIR / "voice_cli.py")
        res = subprocess.run(
            [sys.executable, cli, "--check_env", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1, res.stdout)
        data = json.loads(lines[0])
        for key in (
            "hardware_tier",
            "hardware_summary",
            "use_cuda",
            "vram_gb",
            "ffmpeg_available",
            "engines",
            "recommended_engine",
            "profiles_dir",
            "models_dir",
        ):
            self.assertIn(key, data)
        self.assertIn(data["recommended_engine"], ("piper", "omnivoice", "edge"))
        self.assertEqual(set(data["engines"].keys()), {"piper", "omnivoice", "edge"})

    def test_profile_crud_and_path_traversal_block(self):
        cli = str(VS_DIR / "voice_cli.py")
        created_id = None
        with tempfile.TemporaryDirectory(prefix="lm_vs_prof_") as td:
            ref_wav = Path(td) / "sample.wav"
            sr = 24000
            t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
            sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
            with wave.open(str(ref_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(sig.tobytes())

            try:
                r_save = subprocess.run(
                    [
                        sys.executable,
                        cli,
                        "--save_profile",
                        "--profile_name",
                        "Hồ sơ UnitTest",
                        "--ref_audio",
                        str(ref_wav),
                        "--ref_text",
                        "Xin chào LunaMedia",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(r_save.returncode, 0, r_save.stdout + r_save.stderr)
                saved = json.loads(r_save.stdout)
                self.assertTrue(saved["ok"])
                created_id = saved["profile"]["id"]

                r_list = subprocess.run(
                    [sys.executable, cli, "--list_profiles", "--json"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(r_list.returncode, 0, r_list.stderr)
                profs = json.loads(r_list.stdout)["profiles"]
                self.assertTrue(any(p["id"] == created_id for p in profs))

                # Chặn path traversal
                r_trav = subprocess.run(
                    [sys.executable, cli, "--delete_profile", "--profile_id", "../evil", "--json"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertNotEqual(r_trav.returncode, 0)
                self.assertFalse(json.loads(r_trav.stdout)["ok"])
            finally:
                if created_id:
                    r_del = subprocess.run(
                        [sys.executable, cli, "--delete_profile", "--profile_id", created_id, "--json"],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        check=False,
                    )
                    self.assertEqual(r_del.returncode, 0, r_del.stdout)
                    self.assertTrue(json.loads(r_del.stdout)["ok"])

    def test_video_dubber_srt_and_mux_replace_duck(self):
        sr = 24000
        with tempfile.TemporaryDirectory(prefix="lm_vs_dub_") as td:
            td_p = Path(td)
            srt_p = td_p / "sub_utf8_bom.srt"
            srt_p.write_bytes(
                (
                    "\ufeff1\r\n"
                    "00:00:00,200 --> 00:00:01,100\r\n"
                    "<i>Xin chào</i>\r\nLunaMedia Việt Nam!\r\n\r\n"
                    "2\r\n"
                    "00:00:01,600 --> 00:00:02,600\r\n"
                    "{\\an8}Thử nghiệm lồng tiếng tự động.\r\n"
                ).encode("utf-8")
            )

            cues = vd.parse_srt_file(srt_p)
            self.assertEqual(len(cues), 2)
            self.assertEqual(cues[0][2], "Xin chào LunaMedia Việt Nam!")
            self.assertEqual(cues[1][2], "Thử nghiệm lồng tiếng tự động.")

            cue1_wav = td_p / "cue1.wav"
            cue2_wav = td_p / "cue2.wav"
            for wav_p, freq in ((cue1_wav, 523.25), (cue2_wav, 659.25)):
                s = (0.25 * np.sin(2.0 * np.pi * freq * np.linspace(0, 0.7, int(sr * 0.7))) * 32767.0).astype(np.int16)
                with wave.open(str(wav_p), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(s.tobytes())

            master_wav = td_p / "master.wav"
            dur = vd.assemble_srt_timeline_wav(
                [(cues[0][0], cues[0][1], cue1_wav), (cues[1][0], cues[1][1], cue2_wav)],
                master_wav,
            )
            self.assertGreaterEqual(dur, 2.55)

            src_mp4 = td_p / "clip.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=navy:s=320x180:r=24:d=3",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=220:sample_rate=24000:duration=3",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(src_mp4),
                ],
                check=True,
            )

            out_replace = td_p / "dub_replace.mp4"
            out_duck = td_p / "dub_duck.mp4"
            d_rep = vd.mux_audio_into_video(src_mp4, master_wav, out_replace, mix_mode="replace")
            d_duck = vd.mux_audio_into_video(src_mp4, master_wav, out_duck, mix_mode="duck", orig_volume=0.2)
            self.assertGreaterEqual(d_rep, 2.8)
            self.assertGreaterEqual(d_duck, 2.8)

            for out_p in (out_replace, out_duck):
                pr = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "stream=codec_type,codec_name",
                        "-of",
                        "json",
                        str(out_p),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                stream_types = {s["codec_type"] for s in json.loads(pr.stdout)["streams"]}
                self.assertEqual(stream_types, {"video", "audio"})

    def test_graceful_error_when_missing_engine_or_empty_text(self):
        cli = str(VS_DIR / "voice_cli.py")
        with tempfile.TemporaryDirectory(prefix="lm_vs_err_") as td:
            out_wav = Path(td) / "out.wav"
            # Nếu thiếu piper-tts -> trả lỗi hướng dẫn cài đặt; nếu đã cài -> test văn bản rỗng vẫn trả lỗi graceful
            txt_arg = "Xin chào" if not piper_backend.is_piper_available() else "   "
            r_err = subprocess.run(
                [
                    sys.executable,
                    cli,
                    "--generate",
                    "--engine",
                    "piper",
                    "--text",
                    txt_arg,
                    "--output",
                    str(out_wav),
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_err.returncode, 1)
            payload = json.loads(r_err.stdout)
            self.assertFalse(payload["ok"])
            self.assertTrue(bool(payload.get("error")))


if __name__ == "__main__":
    unittest.main()
