"""
CLI thống nhất cho LunaMedia Voice Studio:
- Tích hợp an toàn với hardware_profiler.py (từ ../watermark_remover) để đọc CPU/RAM/GPU Tier.
- Gửi tiến độ thời gian thực `LUNAMEDIA_PROGRESS|<0..99>|<thông báo tiếng Việt>` ra `stderr`.
- Xuất ĐÚNG 1 dòng JSON UTF-8 hợp lệ ra `stdout`.
- Hỗ trợ: --check_env, --list_profiles, --save_profile, --delete_profile, --install_engine, --generate.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
WM_DIR = BASE_DIR.parent / "watermark_remover"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from edge_backend import DEFAULT_EDGE_VOICE, is_edge_available, synthesize_edge_to_wav
from omnivoice_backend import is_omnivoice_available, synthesize_omnivoice_to_wav
from piper_backend import DEFAULT_PIPER_VOICE, is_piper_available, synthesize_piper_to_wav
from video_dubber import (
    assemble_srt_timeline_wav,
    convert_audio_output,
    mux_audio_into_video,
    parse_srt_file,
)
from voice_profiles import (
    delete_profile,
    get_models_dir,
    get_profiles_dir,
    list_profiles,
    save_profile,
)


def report_progress(percent: int, stage: str) -> None:
    pct = max(0, min(99, int(percent)))
    print(f"LUNAMEDIA_PROGRESS|{pct}|{stage}", file=sys.stderr, flush=True)


def _probe_hardware_safe() -> tuple[int, str, bool, float]:
    """Đọc HardwareProfile từ ../watermark_remover/hardware_profiler.py với fallback an toàn."""
    if WM_DIR.is_dir() and str(WM_DIR) not in sys.path:
        sys.path.insert(0, str(WM_DIR))
    try:
        import hardware_profiler as hp

        prof = hp.probe_hardware_profile(perf_profile="auto", probe_ffmpeg_codecs=False)
        return (
            int(prof.tier),
            str(prof.summary_text),
            bool(prof.use_cuda),
            float(prof.total_vram_gb),
        )
    except Exception:
        import os

        threads = max(1, int(os.cpu_count() or 1))
        use_cuda = False
        vram_gb = 0.0
        gpu_tag = "CPU"
        try:
            import torch

            if torch.cuda.is_available():
                use_cuda = True
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(float(props.total_memory) / (1024.0 ** 3), 2)
                gpu_tag = str(props.name).strip()
        except Exception:
            pass
        tier = 3 if (use_cuda and vram_gb >= 7.0) else (2 if use_cuda else (1 if threads >= 6 else 0))
        return tier, f"Hạng {tier} · {gpu_tag} · {threads}T CPU", use_cuda, vram_gb


def handle_check_env() -> dict[str, Any]:
    tier, hw_summary, use_cuda, vram_gb = _probe_hardware_safe()
    ffmpeg_ok = bool(shutil.which("ffmpeg"))
    piper_ok = is_piper_available()
    omni_ok = is_omnivoice_available()
    edge_ok = is_edge_available()

    if omni_ok and use_cuda and vram_gb >= 4.0:
        recommended = "omnivoice"
    elif piper_ok:
        recommended = "piper"
    elif edge_ok:
        recommended = "edge"
    else:
        recommended = "omnivoice" if (use_cuda and vram_gb >= 4.0) else "piper"

    return {
        "hardware_tier": tier,
        "hardware_summary": hw_summary,
        "use_cuda": use_cuda,
        "vram_gb": vram_gb,
        "ffmpeg_available": ffmpeg_ok,
        "engines": {
            "piper": {
                "available": piper_ok,
                "label": "Piper ONNX (Offline · CPU siêu nhanh)",
                "install_hint": "pip install piper-tts",
            },
            "omnivoice": {
                "available": omni_ok,
                "label": "OmniVoice AI (Offline · GPU CUDA · Clone & Design)",
                "install_hint": "pip install omnivoice soundfile",
            },
            "edge": {
                "available": edge_ok,
                "label": "Edge-TTS (Trực tuyến · Giọng Neural tự nhiên)",
                "install_hint": "pip install edge-tts",
            },
        },
        "recommended_engine": recommended,
        "profiles_dir": str(get_profiles_dir()),
        "models_dir": str(get_models_dir()),
    }


def handle_install_engine(engine_id: str) -> dict[str, Any]:
    engine = (engine_id or "").strip().lower()
    pkg_map = {
        "piper": ["piper-tts"],
        "edge": ["edge-tts"],
        "omnivoice": ["omnivoice", "soundfile"],
    }
    if engine not in pkg_map:
        return {"ok": False, "engine": engine, "message": f"Engine không hợp lệ: '{engine_id}'."}

    pkgs = pkg_map[engine]
    report_progress(10, f"Đang cài đặt {' '.join(pkgs)} qua pip...")
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *pkgs]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout or "").strip().splitlines()[-8:]
        return {
            "ok": False,
            "engine": engine,
            "message": f"Cài đặt {' '.join(pkgs)} thất bại: {' | '.join(err_msg)}",
        }

    report_progress(98, f"Đã cài đặt thành công {engine}.")
    return {
        "ok": True,
        "engine": engine,
        "message": f"Đã cài đặt xong {' '.join(pkgs)}.",
    }


def _synthesize_single_wav(
    engine: str,
    text: str,
    out_wav: Path,
    voice: str,
    speed: float,
    pitch: int,
    voice_design: str,
    ref_audio: str | None,
    ref_text: str,
    progress_cb=None,
) -> float:
    if engine == "piper":
        return synthesize_piper_to_wav(
            text=text,
            output_wav_path=out_wav,
            voice_id=voice or DEFAULT_PIPER_VOICE,
            speed=speed,
            progress_cb=progress_cb,
        )
    if engine == "omnivoice":
        return synthesize_omnivoice_to_wav(
            text=text,
            output_wav_path=out_wav,
            speed=speed,
            voice_design=voice_design,
            ref_audio_path=ref_audio,
            ref_text=ref_text,
            progress_cb=progress_cb,
        )
    if engine == "edge":
        return synthesize_edge_to_wav(
            text=text,
            output_wav_path=out_wav,
            voice_id=voice or DEFAULT_EDGE_VOICE,
            speed=speed,
            pitch_hz=pitch,
            progress_cb=progress_cb,
        )
    raise ValueError(f"Engine không hỗ trợ: '{engine}' (hỗ trợ: piper, omnivoice, edge).")


def handle_generate(args: argparse.Namespace) -> dict[str, Any]:
    engine = (args.engine or "piper").strip().lower()
    if engine not in ("piper", "omnivoice", "edge"):
        raise ValueError(f"Engine không hợp lệ: '{engine}'.")
    if not args.output:
        raise ValueError("Thiếu tham số --output PATH.")

    output_path = Path(args.output).expanduser().resolve()
    is_video = bool(args.video)

    srt_cues: list[tuple[float, float, str]] | None = None
    plain_text = ""
    if args.srt_file:
        report_progress(3, "Đang phân tích tệp phụ đề .srt...")
        srt_cues = parse_srt_file(args.srt_file)
    elif args.text_file:
        tf = Path(args.text_file).expanduser().resolve()
        if not tf.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp văn bản: {tf}")
        plain_text = tf.read_text(encoding="utf-8-sig", errors="replace").strip()
    elif args.text is not None:
        plain_text = args.text.strip()

    if srt_cues is None and not plain_text:
        raise ValueError("Vui lòng cung cấp nội dung qua --text, --text_file hoặc --srt_file.")

    with tempfile.TemporaryDirectory(prefix="lunamedia_voice_") as td:
        td_path = Path(td)
        master_wav = td_path / "master_voice.wav"

        if srt_cues is not None:
            total_cues = len(srt_cues)
            cue_items: list[tuple[float, float, Path]] = []
            for idx, (s_sec, e_sec, cue_txt) in enumerate(srt_cues):
                pct = 6 + int(76 * idx / max(1, total_cues))
                report_progress(pct, f"Đang tổng hợp phụ đề {idx + 1}/{total_cues} ({engine})...")
                cue_wav = td_path / f"cue_{idx:04d}.wav"
                _synthesize_single_wav(
                    engine=engine,
                    text=cue_txt,
                    out_wav=cue_wav,
                    voice=args.voice or "",
                    speed=args.speed,
                    pitch=args.pitch,
                    voice_design=args.voice_design or "",
                    ref_audio=args.ref_audio,
                    ref_text=args.ref_text or "",
                    progress_cb=None,
                )
                cue_items.append((s_sec, e_sec, cue_wav))
            report_progress(85, "Đang căn chỉnh chuỗi âm thanh theo mốc thời gian SRT...")
            duration_sec = assemble_srt_timeline_wav(cue_items, master_wav)
        else:
            duration_sec = _synthesize_single_wav(
                engine=engine,
                text=plain_text,
                out_wav=master_wav,
                voice=args.voice or "",
                speed=args.speed,
                pitch=args.pitch,
                voice_design=args.voice_design or "",
                ref_audio=args.ref_audio,
                ref_text=args.ref_text or "",
                progress_cb=report_progress,
            )

        if is_video:
            duration_sec = mux_audio_into_video(
                video_path=args.video,
                dub_wav_path=master_wav,
                output_video_path=output_path,
                mix_mode=args.mix_mode or "replace",
                orig_volume=args.orig_volume,
                progress_cb=report_progress,
            )
            summary = (
                f"Đã lồng tiếng video ({engine}, {duration_sec:.1f}s, "
                f"chế độ {'trộn nền' if args.mix_mode == 'duck' else 'thay tiếng gốc'}): {output_path.name}"
            )
        else:
            report_progress(95, "Đang ghi tệp âm thanh đầu ra...")
            convert_audio_output(master_wav, output_path)
            summary = f"Đã tạo giọng nói ({engine}, {duration_sec:.1f}s): {output_path.name}"

    report_progress(99, "Hoàn tất!")
    return {
        "ok": True,
        "output_path": str(output_path),
        "engine": engine,
        "duration_seconds": round(float(duration_sec), 2),
        "is_video": is_video,
        "summary_text": summary,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LunaMedia Voice Studio CLI")
    parser.add_argument("--json", action="store_true", help="Xuất kết quả 1 dòng JSON UTF-8 ra stdout.")

    # Các lệnh chính
    parser.add_argument("--check_env", action="store_true")
    parser.add_argument("--list_profiles", action="store_true")
    parser.add_argument("--save_profile", action="store_true")
    parser.add_argument("--delete_profile", action="store_true")
    parser.add_argument("--install_engine", type=str, choices=["piper", "omnivoice", "edge"])
    parser.add_argument("--generate", action="store_true")

    # Tham số Profile
    parser.add_argument("--profile_name", type=str, default="")
    parser.add_argument("--profile_id", type=str, default="")
    parser.add_argument("--language", type=str, default="vi")

    # Tham số Generate
    parser.add_argument("--engine", type=str, default="piper", choices=["piper", "omnivoice", "edge"])
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--text_file", type=str, default=None)
    parser.add_argument("--srt_file", type=str, default=None)
    parser.add_argument("--voice", type=str, default="")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch", type=int, default=0)
    parser.add_argument("--voice_design", type=str, default="")
    parser.add_argument("--ref_audio", type=str, default=None)
    parser.add_argument("--ref_text", type=str, default="")
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--mix_mode", type=str, default="replace", choices=["replace", "duck"])
    parser.add_argument("--orig_volume", type=float, default=0.2)
    parser.add_argument("--output", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.check_env:
            payload = handle_check_env()
            print(json.dumps(payload, ensure_ascii=False), flush=True)
            return 0

        if args.list_profiles:
            payload = {"profiles": list_profiles()}
            print(json.dumps(payload, ensure_ascii=False), flush=True)
            return 0

        if args.save_profile:
            if not args.profile_name or not args.ref_audio:
                raise ValueError("Cần cung cấp --profile_name và --ref_audio khi lưu hồ sơ giọng.")
            prof = save_profile(
                name=args.profile_name,
                ref_audio_path=args.ref_audio,
                ref_text=args.ref_text or "",
                language=args.language or "vi",
            )
            print(json.dumps({"ok": True, "profile": prof}, ensure_ascii=False), flush=True)
            return 0

        if args.delete_profile:
            if not args.profile_id:
                raise ValueError("Cần cung cấp --profile_id để xóa hồ sơ.")
            delete_profile(args.profile_id)
            print(json.dumps({"ok": True}, ensure_ascii=False), flush=True)
            return 0

        if args.install_engine:
            payload = handle_install_engine(args.install_engine)
            print(json.dumps(payload, ensure_ascii=False), flush=True)
            return 0 if payload.get("ok") else 1

        if args.generate:
            payload = handle_generate(args)
            print(json.dumps(payload, ensure_ascii=False), flush=True)
            return 0

        raise ValueError("Vui lòng chỉ định lệnh (--check_env, --list_profiles, --save_profile, --delete_profile, --install_engine, hoặc --generate).")
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
