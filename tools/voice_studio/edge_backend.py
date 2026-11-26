"""
Backend Edge-TTS (Trực tuyến · Giọng Neural tự nhiên) cho LunaMedia Voice Studio:
- Hỗ trợ giọng Việt, Anh, Nhật, Hàn (vi-VN-HoaiMyNeural, vi-VN-NamMinhNeural, ...).
- Hỗ trợ điều chỉnh tốc độ (--speed -> +X%/-X%) và cao độ (--pitch -> +XHz/-XHz).
- Chia đoạn dài mượt mà và ghép thành tệp WAV chuẩn PCM bằng FFmpeg.
"""

from __future__ import annotations

import asyncio
import importlib.util
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Callable

from piper_backend import _concat_wav_files, split_text_for_tts

DEFAULT_EDGE_VOICE = "vi-VN-HoaiMyNeural"

EDGE_VOICES: list[tuple[str, str]] = [
    ("vi-VN-HoaiMyNeural", "Tiếng Việt · Hoài My (Nữ)"),
    ("vi-VN-NamMinhNeural", "Tiếng Việt · Nam Minh (Nam)"),
    ("en-US-AvaMultilingualNeural", "English (US) · Ava (Nữ, đọc được Việt + Anh)"),
    ("en-US-AndrewMultilingualNeural", "English (US) · Andrew (Nam, đọc được Việt + Anh)"),
    ("en-US-EmmaMultilingualNeural", "English (US) · Emma (Nữ, đọc được Việt + Anh)"),
    ("en-US-BrianMultilingualNeural", "English (US) · Brian (Nam, đọc được Việt + Anh)"),
    ("en-US-JennyNeural", "English (US) · Jenny (Nữ)"),
    ("en-US-AriaNeural", "English (US) · Aria (Nữ)"),
    ("en-US-GuyNeural", "English (US) · Guy (Nam)"),
    ("en-GB-SoniaNeural", "English (UK) · Sonia (Nữ)"),
    ("en-GB-RyanNeural", "English (UK) · Ryan (Nam)"),
    ("en-AU-NatashaNeural", "English (Úc) · Natasha (Nữ)"),
    ("ja-JP-NanamiNeural", "Tiếng Nhật · Nanami (Nữ)"),
    ("ko-KR-SunHiNeural", "Tiếng Hàn · SunHi (Nữ)"),
]


def is_edge_available() -> bool:
    return importlib.util.find_spec("edge_tts") is not None


def _format_rate(speed: float) -> str:
    spd = max(0.5, min(2.0, float(speed or 1.0)))
    pct = int(round((spd - 1.0) * 100.0))
    return f"{pct:+d}%"


def _format_pitch(pitch_hz: int) -> str:
    hz = max(-50, min(50, int(pitch_hz or 0)))
    return f"{hz:+d}Hz"


async def _edge_save_mp3(text: str, voice: str, rate: str, pitch: str, mp3_path: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(str(mp3_path))


def _mp3_to_wav(mp3_path: Path, wav_path: Path, ffmpeg_bin: str) -> None:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(mp3_path),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not wav_path.is_file():
        raise RuntimeError(f"FFmpeg không giải mã được âm thanh Edge-TTS: {(res.stderr or '').strip()}")


def synthesize_edge_to_wav(
    text: str,
    output_wav_path: str | Path,
    voice_id: str = DEFAULT_EDGE_VOICE,
    speed: float = 1.0,
    pitch_hz: int = 0,
    progress_cb: Callable[[int, str], None] | None = None,
) -> float:
    """Tổng hợp giọng nói trực tuyến qua Edge-TTS ra tệp WAV 24kHz mono, trả về thời lượng (giây)."""
    if not is_edge_available():
        raise RuntimeError(
            "Chưa cài đặt gói 'edge-tts'. Vui lòng bấm nút 'Cài đặt' trên Edge-TTS hoặc chạy: pip install edge-tts"
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Cần FFmpeg trong PATH để chuyển đổi luồng âm thanh Edge-TTS sang WAV.")

    chunks = split_text_for_tts(text, max_chars=520)
    if not chunks:
        raise ValueError("Nội dung văn bản đầu vào đang trống.")

    voice = (voice_id or DEFAULT_EDGE_VOICE).strip() or DEFAULT_EDGE_VOICE
    rate_str = _format_rate(speed)
    pitch_str = _format_pitch(pitch_hz)

    out_path = Path(output_wav_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / f".edge_parts_{out_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    part_wavs: list[Path] = []
    temp_files: list[Path] = []
    try:
        total = len(chunks)
        for idx, chunk in enumerate(chunks):
            if progress_cb:
                pct = 15 + int(70 * idx / max(1, total))
                progress_cb(pct, f"Đang tải giọng Edge-TTS trực tuyến (đoạn {idx + 1}/{total})...")
            mp3_p = tmp_dir / f"part_{idx:04d}.mp3"
            wav_p = tmp_dir / f"part_{idx:04d}.wav"
            temp_files.extend([mp3_p, wav_p])
            try:
                asyncio.run(_edge_save_mp3(chunk, voice, rate_str, pitch_str, mp3_p))
            except Exception as exc:
                raise RuntimeError(
                    f"Lỗi kết nối Edge-TTS trực tuyến (kiểm tra mạng hoặc tên giọng '{voice}'): {exc}"
                ) from exc
            _mp3_to_wav(mp3_p, wav_p, ffmpeg_bin)
            part_wavs.append(wav_p)

        dur = _concat_wav_files(part_wavs, out_path, pause_sec=0.12)
        if progress_cb:
            progress_cb(90, "Đã tải và ghép xong âm thanh Edge-TTS.")
        return dur
    finally:
        for f in temp_files:
            f.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
