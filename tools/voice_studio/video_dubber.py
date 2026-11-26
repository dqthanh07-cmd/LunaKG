"""
Bộ xử lý phụ đề .srt và lồng tiếng video (Video Dubber) cho LunaMedia Voice Studio:
- Parse tệp .srt UTF-8 (hỗ trợ UTF-8 BOM, CRLF, nhiều dòng, bỏ thẻ HTML/ASS) -> [(start_sec, end_sec, text), ...].
- Ghép chuỗi âm thanh từng câu theo đúng mốc thời gian SRT (dùng wave/numpy + tự co tốc độ bằng FFmpeg
  nếu câu đọc lấn sang mốc câu kế tiếp).
- Lồng tiếng vào video gốc bằng `ffmpeg -c:v copy` (không encode lại hình, giữ nguyên chất lượng)
  với 2 chế độ:
  * `replace`: thay thế hoàn toàn âm thanh gốc.
  * `duck`: trộn âm thanh nền gốc theo `orig_volume` (0.0..1.0) + giọng lồng tiếng 100%.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Callable

import numpy as np

_TIMESTAMP_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")


def _ts_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    ms_padded = ms.ljust(3, "0")[:3]
    return int(h) * 3600.0 + int(m) * 60.0 + int(s) + int(ms_padded) / 1000.0


def parse_srt_text(content: str) -> list[tuple[float, float, str]]:
    """Phân tích nội dung .srt thành danh sách [(start_sec, end_sec, text), ...]."""
    if not content:
        return []

    text_norm = re.sub(r"\r+\n", "\n", content.lstrip("\ufeff")).replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text_norm.strip())
    cues: list[tuple[float, float, str]] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue

        ts_idx = -1
        ts_match = None
        for idx, ln in enumerate(lines[:2]):
            m = _TIMESTAMP_RE.match(ln)
            if m:
                ts_idx = idx
                ts_match = m
                break

        if ts_match is None:
            continue

        start_sec = _ts_to_seconds(*ts_match.groups()[:4])
        end_sec = _ts_to_seconds(*ts_match.groups()[4:])
        if end_sec < start_sec:
            end_sec = start_sec

        body = " ".join(lines[ts_idx + 1 :])
        body = _TAG_RE.sub("", body)
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            cues.append((start_sec, end_sec, body))

    cues.sort(key=lambda c: c[0])
    return cues


def parse_srt_file(srt_path: str | Path) -> list[tuple[float, float, str]]:
    """Đọc tệp .srt UTF-8 (hoặc UTF-8 BOM) thành danh sách [(start_sec, end_sec, text), ...]."""
    path = Path(srt_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp phụ đề SRT: {path}")
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    cues = parse_srt_text(content)
    if not cues:
        raise ValueError(f"Tệp phụ đề SRT không có dòng lời thoại hợp lệ: {path.name}")
    return cues


def _read_wav_as_mono_f32(wav_path: Path, target_sr: int = 24000) -> np.ndarray:
    """Đọc WAV sang mảng 1D float32 tại target_sr; tự resample nếu cần."""
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Độ sâu bit WAV không hỗ trợ ({sw * 8}-bit): {wav_path.name}")

    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)

    if sr > 0 and sr != target_sr and len(arr) > 1:
        new_len = max(1, int(round(len(arr) * float(target_sr) / float(sr))))
        old_x = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
        new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        arr = np.interp(new_x, old_x, arr).astype(np.float32)

    return arr


def _fit_cue_audio_ffmpeg(wav_path: Path, max_duration: float, out_wav: Path) -> Path:
    """Nén nhẹ tốc độ (atempo <= 1.35) khi câu đọc dài hơn khoảng trống trước câu kế tiếp."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or max_duration <= 0.15:
        return wav_path

    with wave.open(str(wav_path), "rb") as wf:
        cur_dur = float(wf.getnframes()) / float(wf.getframerate() or 24000)
    if cur_dur <= max_duration or cur_dur <= 0.05:
        return wav_path

    ratio = min(1.35, cur_dur / max_duration)
    if ratio <= 1.03:
        return wav_path

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-filter:a",
        f"atempo={ratio:.4f}",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode == 0 and out_wav.is_file():
        return out_wav
    return wav_path


def assemble_srt_timeline_wav(
    cue_items: list[tuple[float, float, Path]],
    output_wav_path: str | Path,
    sample_rate: int = 24000,
) -> float:
    """
    Ghép danh sách [(start_sec, end_sec, cue_wav_path), ...] lên trục thời gian SRT chuẩn xác
    và xuất ra tệp WAV mono 16-bit PCM. Trả về tổng thời lượng (giây).
    """
    if not cue_items:
        raise ValueError("Danh sách đoạn âm thanh SRT trống.")

    tmp_fit_dir = Path(output_wav_path).resolve().parent / ".srt_fit_tmp"
    tmp_fit_dir.mkdir(parents=True, exist_ok=True)
    fitted_files: list[Path] = []
    segments: list[tuple[int, np.ndarray]] = []
    max_end_sample = 0

    try:
        for idx, (start_sec, end_sec, wav_p) in enumerate(cue_items):
            start_s = max(0.0, float(start_sec))
            next_start = float(cue_items[idx + 1][0]) if idx + 1 < len(cue_items) else float(end_sec)
            slot_dur = max(0.0, next_start - start_s - 0.04) if next_start > start_s else 0.0

            src_to_read = wav_p
            if slot_dur > 0.25:
                fit_p = tmp_fit_dir / f"fit_{idx:04d}.wav"
                fitted = _fit_cue_audio_ffmpeg(wav_p, slot_dur, fit_p)
                if fitted == fit_p:
                    fitted_files.append(fit_p)
                src_to_read = fitted

            samples = _read_wav_as_mono_f32(src_to_read, target_sr=sample_rate)
            start_idx = int(round(start_s * sample_rate))
            # Chống đè mạnh lên câu kế tiếp nếu câu vẫn hơi dài
            if idx + 1 < len(cue_items):
                next_idx = max(start_idx + 1, int(round(max(0.0, next_start - 0.02) * sample_rate)))
                if start_idx + len(samples) > next_idx:
                    samples = samples[: next_idx - start_idx].copy()
                    fade_n = min(int(0.015 * sample_rate), len(samples))
                    if fade_n > 1:
                        samples[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

            segments.append((start_idx, samples))
            max_end_sample = max(max_end_sample, start_idx + len(samples))

        # Đảm bảo ít nhất bằng end_sec cuối cùng
        last_end_sample = int(round(max(c[1] for c in cue_items) * sample_rate))
        total_samples = max(1, max_end_sample, last_end_sample)

        timeline = np.zeros(total_samples, dtype=np.float32)
        for start_idx, samples in segments:
            end_idx = min(total_samples, start_idx + len(samples))
            if end_idx > start_idx:
                timeline[start_idx:end_idx] += samples[: end_idx - start_idx]

        pcm16 = (np.clip(timeline, -1.0, 1.0) * 32767.0).astype(np.int16)
        out_path = Path(output_wav_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())

        return float(total_samples) / float(sample_rate)
    finally:
        for p in fitted_files:
            p.unlink(missing_ok=True)
        try:
            tmp_fit_dir.rmdir()
        except OSError:
            pass


def _probe_audio_and_duration(media_path: Path) -> tuple[bool, float]:
    """Kiểm tra tệp media có luồng âm thanh và thời lượng (giây) qua ffprobe."""
    ffprobe_bin = shutil.which("ffprobe")
    has_audio = False
    duration = 0.0
    if not ffprobe_bin:
        return True, 0.0

    try:
        res_a = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        has_audio = res_a.returncode == 0 and "audio" in (res_a.stdout or "").lower()
    except Exception:
        has_audio = False

    try:
        res_d = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res_d.returncode == 0 and (res_d.stdout or "").strip():
            duration = float(res_d.stdout.strip().splitlines()[0])
    except Exception:
        duration = 0.0

    return has_audio, max(0.0, duration)


def convert_audio_output(src_wav_path: Path, output_audio_path: Path) -> Path:
    """Chuyển WAV sang định dạng đích (.wav / .mp3 / .m4a / .flac) hoặc sao chép nếu là .wav."""
    output_audio_path = Path(output_audio_path).resolve()
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_audio_path.suffix.lower()

    if ext == ".wav" or not ext:
        if src_wav_path.resolve() != output_audio_path:
            shutil.copy2(src_wav_path, output_audio_path)
        return output_audio_path

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(f"Cần FFmpeg để xuất định dạng '{ext}'. Vui lòng dùng .wav hoặc cài FFmpeg.")

    codec_args = ["-c:a", "libmp3lame", "-q:a", "2"] if ext == ".mp3" else (
        ["-c:a", "aac", "-b:a", "192k"] if ext in (".m4a", ".aac") else ["-c:a", "flac"]
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_wav_path),
        *codec_args,
        str(output_audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg chuyển đổi âm thanh thất bại: {(res.stderr or '').strip()}")
    return output_audio_path


def mux_audio_into_video(
    video_path: str | Path,
    dub_wav_path: str | Path,
    output_video_path: str | Path,
    mix_mode: str = "replace",
    orig_volume: float = 0.2,
    progress_cb: Callable[[int, str], None] | None = None,
) -> float:
    """
    Lồng tiếng vào video gốc bằng `ffmpeg -c:v copy` (giữ nguyên 100% chất lượng hình):
    - `replace`: thay thế hoàn toàn luồng tiếng gốc.
    - `duck`: giữ tiếng gốc ở mức `orig_volume` (0.0..1.0) trộn với giọng lồng tiếng 100%.
    Trả về thời lượng video đầu ra (giây).
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Không tìm thấy FFmpeg trong hệ thống để ghép giọng lồng tiếng vào video.")

    vid_in = Path(video_path).expanduser().resolve()
    aud_in = Path(dub_wav_path).expanduser().resolve()
    vid_out = Path(output_video_path).expanduser().resolve()

    if not vid_in.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp video đầu vào: {vid_in}")
    if not aud_in.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp âm thanh lồng tiếng: {aud_in}")

    vid_out.parent.mkdir(parents=True, exist_ok=True)
    mode = (mix_mode or "replace").strip().lower()
    if mode not in ("replace", "duck"):
        mode = "replace"
    vol = max(0.0, min(1.0, float(orig_volume if orig_volume is not None else 0.2)))

    has_orig_audio, vid_dur = _probe_audio_and_duration(vid_in)
    dub_dur = 0.0
    try:
        with wave.open(str(aud_in), "rb") as wf:
            dub_dur = float(wf.getnframes()) / float(wf.getframerate() or 24000)
    except Exception:
        pass

    if progress_cb:
        progress_cb(94, "Đang ghép giọng lồng tiếng vào video (-c:v copy)...")

    if mode == "duck" and has_orig_audio:
        filter_complex = (
            f"[0:a]volume={vol:.3f}[bg];"
            f"[1:a]apad,volume=1.0[fg];"
            f"[bg][fg]amix=inputs=2:duration=first:dropout_transition=0.2:normalize=0,"
            f"alimiter=limit=0.98[aout]"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(vid_in),
            "-i",
            str(aud_in),
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(vid_out),
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(vid_in),
            "-i",
            str(aud_in),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
        ]
        if vid_dur > 0 and dub_dur >= vid_dur:
            cmd.append("-shortest")
        cmd.append(str(vid_out))

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg lồng tiếng video thất bại: {(res.stderr or '').strip()}")

    _, out_dur = _probe_audio_and_duration(vid_out)
    return out_dur if out_dur > 0 else max(vid_dur, dub_dur)
