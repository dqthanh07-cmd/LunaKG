"""
Backend Piper ONNX (Offline · CPU siêu nhanh) cho LunaMedia Voice Studio.
- Hỗ trợ giọng tiếng Việt chính: vi_VN-vais1000-medium, vi_VN-25hours_single-low; giọng tiếng Anh
  en_US-kristin/norman/joe-medium, en_GB-cori-high, en_GB-alba-medium
  (và mọi giọng chuẩn rhasspy/piper-voices dạng <lang>_<REGION>-<speaker>-<quality>).
- Tự động tải tệp .onnx và .onnx.json từ Hugging Face (rhasspy/piper-voices) khi chạy lần đầu,
  lưu tại %LOCALAPPDATA%\\LunaMedia\\models\\voice\\piper\\.
- Chia đoạn văn bản dài theo dấu câu, hỗ trợ điều chỉnh tốc độ (--speed -> length_scale).
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import urllib.request
import wave
from pathlib import Path
from typing import Any, Callable

from voice_profiles import get_models_dir

DEFAULT_PIPER_VOICE = "vi_VN-vais1000-medium"

KNOWN_PIPER_VOICES: dict[str, dict[str, str]] = {
    "vi_VN-vais1000-medium": {
        "repo_path": "vi/vi_VN/vais1000/medium",
        "label": "Tiếng Việt · Nữ (VAIS-1000 Medium)",
    },
    "vi_VN-25hours_single-low": {
        "repo_path": "vi/vi_VN/25hours_single/low",
        "label": "Tiếng Việt · 25Hours Single (Nhẹ, nhanh)",
    },
    # Giọng tiếng Anh: chỉ chọn giọng có dữ liệu huấn luyện giấy phép thoáng (public domain / CC0 / CC BY 4.0).
    # Bỏ lessac và các giọng fine-tune từ lessac (chỉ dùng cho nghiên cứu) và giọng CC BY-NC-SA.
    "en_US-kristin-medium": {
        "repo_path": "en/en_US/kristin/medium",
        "label": "English US · Kristin (Nữ, public domain)",
    },
    "en_US-norman-medium": {
        "repo_path": "en/en_US/norman/medium",
        "label": "English US · Norman (Nam, public domain)",
    },
    "en_US-joe-medium": {
        "repo_path": "en/en_US/joe/medium",
        "label": "English US · Joe (Nam, CC0)",
    },
    "en_GB-cori-high": {
        "repo_path": "en/en_GB/cori/high",
        "label": "English UK · Cori (Nữ, chất lượng cao, public domain)",
    },
    "en_GB-alba-medium": {
        "repo_path": "en/en_GB/alba/medium",
        "label": "English UK · Alba (Nữ giọng Scotland, CC BY 4.0)",
    },
}

# Cache mô hình Piper đã nạp trong tiến trình hiện tại: lồng tiếng .srt gọi tổng hợp cho từng câu,
# không cần nạp lại tệp .onnx mỗi câu. Cache tự mất khi tiến trình voice_cli kết thúc.
_PIPER_VOICE_CACHE: dict[str, Any] = {}


def is_piper_available() -> bool:
    return importlib.util.find_spec("piper") is not None


def get_piper_models_dir() -> Path:
    path = get_models_dir() / "piper"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_hf_subpath(voice_id: str) -> str:
    if voice_id in KNOWN_PIPER_VOICES:
        return KNOWN_PIPER_VOICES[voice_id]["repo_path"]
    # Dạng chuẩn: <lang>_<REGION>-<speaker>-<quality>
    m = re.match(r"^([a-z]{2,3})_([A-Z]{2})-([A-Za-z0-9_]+)-([a-z_]+)$", voice_id.strip())
    if not m:
        raise ValueError(
            f"Tên giọng Piper không hợp lệ: '{voice_id}'. "
            "Ví dụ hợp lệ: vi_VN-vais1000-medium hoặc vi_VN-25hours_single-low."
        )
    lang, region, speaker, quality = m.groups()
    return f"{lang}/{lang}_{region}/{speaker}/{quality}"


def ensure_piper_voice_files(
    voice_id: str = DEFAULT_PIPER_VOICE,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[Path, Path]:
    """Đảm bảo tệp .onnx và .onnx.json tồn tại cục bộ; tự tải từ Hugging Face nếu chưa có."""
    voice_id = (voice_id or DEFAULT_PIPER_VOICE).strip() or DEFAULT_PIPER_VOICE
    models_dir = get_piper_models_dir()
    onnx_path = models_dir / f"{voice_id}.onnx"
    json_path = models_dir / f"{voice_id}.onnx.json"

    if onnx_path.is_file() and json_path.is_file() and onnx_path.stat().st_size > 100_000:
        return onnx_path, json_path

    subpath = _resolve_hf_subpath(voice_id)
    files_to_fetch = [
        (f"{subpath}/{voice_id}.onnx", onnx_path),
        (f"{subpath}/{voice_id}.onnx.json", json_path),
    ]

    if progress_cb:
        progress_cb(12, f"Đang tải mô hình giọng Piper ({voice_id}) từ Hugging Face...")

    use_hf_hub = importlib.util.find_spec("huggingface_hub") is not None
    for idx, (hf_rel_path, dst_path) in enumerate(files_to_fetch):
        if dst_path.is_file() and dst_path.stat().st_size > 100:
            continue

        tmp_dst = dst_path.with_suffix(dst_path.suffix + ".tmp")
        if use_hf_hub:
            try:
                from huggingface_hub import hf_hub_download

                cached = hf_hub_download(
                    repo_id="rhasspy/piper-voices",
                    filename=hf_rel_path,
                    local_dir=str(models_dir / "_hf_cache"),
                )
                import shutil

                shutil.copy2(cached, tmp_dst)
                tmp_dst.replace(dst_path)
                if progress_cb:
                    progress_cb(25 + idx * 12, f"Đã tải xong {dst_path.name}")
                continue
            except Exception:
                tmp_dst.unlink(missing_ok=True)

        url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{hf_rel_path}"
        req = urllib.request.Request(url, headers={"User-Agent": "LunaMedia-VoiceStudio/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, tmp_dst.open("wb") as fout:
                while True:
                    chunk = resp.read(1024 * 128)
                    if not chunk:
                        break
                    fout.write(chunk)
            tmp_dst.replace(dst_path)
            if progress_cb:
                progress_cb(25 + idx * 12, f"Đã tải xong {dst_path.name}")
        except Exception as exc:
            tmp_dst.unlink(missing_ok=True)
            raise RuntimeError(
                f"Không thể tải tệp giọng Piper '{dst_path.name}' từ Hugging Face: {exc}"
            ) from exc

    return onnx_path, json_path


def split_text_for_tts(text: str, max_chars: int = 260) -> list[str]:
    """Chia văn bản dài theo đoạn và dấu câu để tổng hợp giọng mượt, không tràn bộ nhớ."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    sentences = re.split(r"(?<=[.!?;:…。！？])\s+", clean)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            # Cắt theo dấu phẩy hoặc khoảng trắng nếu một câu quá dài
            sub_parts = re.split(r"(?<=[,，])\s+", sent)
            for sub in sub_parts:
                sub = sub.strip()
                if not sub:
                    continue
                if len(sub) > max_chars:
                    words = sub.split(" ")
                    buf = ""
                    for w in words:
                        cand = f"{buf} {w}".strip()
                        if len(cand) > max_chars and buf:
                            chunks.append(buf)
                            buf = w
                        else:
                            buf = cand
                    if buf:
                        if cur:
                            chunks.append(cur)
                            cur = ""
                        chunks.append(buf)
                elif len(cur) + len(sub) + 1 <= max_chars:
                    cur = f"{cur} {sub}".strip()
                else:
                    if cur:
                        chunks.append(cur)
                    cur = sub
        elif len(cur) + len(sent) + 1 <= max_chars:
            cur = f"{cur} {sent}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks


def _synthesize_chunk_to_wav(voice: Any, text: str, wav_path: Path, length_scale: float) -> None:
    """Tương thích cả piper-tts >= 1.3 (SynthesisConfig + synthesize_wav) lẫn bản cũ."""
    import piper

    syn_cfg_cls = getattr(piper, "SynthesisConfig", None)
    if syn_cfg_cls is not None and hasattr(voice, "synthesize_wav"):
        syn_cfg = syn_cfg_cls(length_scale=length_scale)
        with wave.open(str(wav_path), "wb") as wf:
            voice.synthesize_wav(text, wf, syn_config=syn_cfg)
        return

    with wave.open(str(wav_path), "wb") as wf:
        if hasattr(voice, "synthesize"):
            sig = inspect.signature(voice.synthesize)
            if "length_scale" in sig.parameters:
                voice.synthesize(text, wf, length_scale=length_scale)
                return
            if "syn_config" in sig.parameters and syn_cfg_cls is not None:
                voice.synthesize(text, wf, syn_config=syn_cfg_cls(length_scale=length_scale))
                return
            voice.synthesize(text, wf)
            return
        raise RuntimeError("Phiên bản piper-tts hiện tại không hỗ trợ hàm synthesize/synthesize_wav.")


def _concat_wav_files(part_paths: list[Path], output_wav: Path, pause_sec: float = 0.12) -> float:
    """Nối các tệp WAV cùng định dạng thành 1 tệp WAV hoàn chỉnh, trả về thời lượng (giây)."""
    if not part_paths:
        raise ValueError("Không có đoạn âm thanh nào để ghép.")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    params = None
    total_frames = 0
    framerate = 22050

    with wave.open(str(output_wav), "wb") as out_wf:
        for idx, p in enumerate(part_paths):
            with wave.open(str(p), "rb") as in_wf:
                cur_params = in_wf.getparams()
                if params is None:
                    params = cur_params
                    framerate = cur_params.framerate
                    out_wf.setnchannels(cur_params.nchannels)
                    out_wf.setsampwidth(cur_params.sampwidth)
                    out_wf.setframerate(cur_params.framerate)
                data = in_wf.readframes(in_wf.getnframes())
                out_wf.writeframes(data)
                total_frames += in_wf.getnframes()

                if idx < len(part_paths) - 1 and pause_sec > 0.0:
                    silence_frames = int(round(framerate * pause_sec))
                    silence_bytes = b"\x00" * (silence_frames * params.nchannels * params.sampwidth)
                    out_wf.writeframes(silence_bytes)
                    total_frames += silence_frames

    return float(total_frames) / float(framerate) if framerate > 0 else 0.0


def _load_piper_voice(onnx_path: Path, json_path: Path) -> Any:
    """Nạp PiperVoice một lần cho mỗi tệp .onnx trong tiến trình, các lần sau dùng lại."""
    key = str(Path(onnx_path).resolve()).lower()
    cached = _PIPER_VOICE_CACHE.get(key)
    if cached is not None:
        return cached

    from piper import PiperVoice

    load_sig = inspect.signature(PiperVoice.load)
    if "config_path" in load_sig.parameters:
        voice = PiperVoice.load(str(onnx_path), config_path=str(json_path))
    else:
        voice = PiperVoice.load(str(onnx_path))
    _PIPER_VOICE_CACHE[key] = voice
    return voice


def synthesize_piper_to_wav(
    text: str,
    output_wav_path: str | Path,
    voice_id: str = DEFAULT_PIPER_VOICE,
    speed: float = 1.0,
    progress_cb: Callable[[int, str], None] | None = None,
) -> float:
    """Tổng hợp giọng nói offline bằng Piper ONNX ra tệp WAV, trả về thời lượng (giây)."""
    if not is_piper_available():
        raise RuntimeError(
            "Chưa cài đặt gói 'piper-tts'. Vui lòng bấm nút 'Cài đặt' trên Piper hoặc chạy: pip install piper-tts"
        )

    chunks = split_text_for_tts(text, max_chars=260)
    if not chunks:
        raise ValueError("Nội dung văn bản đầu vào đang trống.")

    speed_clamped = max(0.5, min(2.0, float(speed or 1.0)))
    length_scale = 1.0 / speed_clamped

    onnx_path, json_path = ensure_piper_voice_files(voice_id=voice_id, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(42, f"Đang nạp mô hình Piper ({onnx_path.stem})...")

    voice = _load_piper_voice(onnx_path, json_path)

    out_path = Path(output_wav_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if len(chunks) == 1:
        if progress_cb:
            progress_cb(65, "Đang tổng hợp giọng nói Piper ONNX...")
        _synthesize_chunk_to_wav(voice, chunks[0], out_path, length_scale)
        with wave.open(str(out_path), "rb") as wf:
            dur = float(wf.getnframes()) / float(wf.getframerate() or 22050)
        if progress_cb:
            progress_cb(90, "Đã tổng hợp xong âm thanh Piper.")
        return dur

    tmp_dir = out_path.parent / f".piper_parts_{out_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_paths: list[Path] = []
    try:
        total = len(chunks)
        for idx, chunk in enumerate(chunks):
            if progress_cb:
                pct = 45 + int(42 * idx / max(1, total))
                progress_cb(pct, f"Đang đọc đoạn {idx + 1}/{total} bằng Piper ONNX...")
            part_wav = tmp_dir / f"part_{idx:04d}.wav"
            _synthesize_chunk_to_wav(voice, chunk, part_wav, length_scale)
            part_paths.append(part_wav)
        dur = _concat_wav_files(part_paths, out_path, pause_sec=0.12)
        if progress_cb:
            progress_cb(90, "Đã ghép xong âm thanh Piper.")
        return dur
    finally:
        for p in part_paths:
            p.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
