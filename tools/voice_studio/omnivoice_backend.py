"""
Backend OmniVoice AI (Apache 2.0, k2-fsa/OmniVoice) cho LunaMedia Voice Studio:
- Hỗ trợ 3 chế độ:
  1. TTS tiếng Việt tiêu chuẩn
  2. Zero-shot Voice Cloning (từ ref_audio 3–15s + ref_text)
  3. Voice Design (mô tả giọng bằng văn bản instruct)
- Chạy torch.float16 trên GPU CUDA (SM >= 7.0) khi có, tự giữ float32 trên Pascal SM <= 6.1 hoặc CPU.
- Kiểm tra cài đặt gói & VRAM trước khi nạp model, trả lỗi tiếng Việt rõ ràng nếu thiếu.
"""

from __future__ import annotations

import importlib.util
import os
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from piper_backend import split_text_for_tts
from voice_profiles import get_models_dir

OMNIVOICE_REPO_ID = "k2-fsa/OmniVoice"
DEFAULT_SAMPLE_RATE = 24000

# Cache mô hình đã nạp trong tiến trình hiện tại (tự giải phóng khi tiến trình voice_cli kết thúc).
_OMNI_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def is_omnivoice_available() -> bool:
    return (
        importlib.util.find_spec("omnivoice") is not None
        and importlib.util.find_spec("soundfile") is not None
        and importlib.util.find_spec("torch") is not None
    )


def get_omnivoice_cache_dir() -> Path:
    path = get_models_dir() / "omnivoice"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _choose_device_and_dtype() -> tuple[str, Any, float]:
    """Kiểm tra GPU CUDA, SM và VRAM trống để chọn device_map và torch dtype an toàn."""
    import torch

    if not torch.cuda.is_available():
        return "cpu", torch.float32, 0.0

    props = torch.cuda.get_device_properties(0)
    free_gb = float(props.total_memory) / (1024.0 ** 3)
    try:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_gb = float(free_bytes) / (1024.0 ** 3)
    except Exception:
        pass

    if free_gb < 2.2:
        # VRAM trống quá thấp: fallback CPU để tránh OOM khi nạp mô hình LLM-TTS
        return "cpu", torch.float32, free_gb

    dtype = torch.float16 if int(props.major) >= 7 else torch.float32
    return "cuda:0", dtype, free_gb


def _to_mono_float32(audio_obj: Any) -> np.ndarray:
    """Chuẩn hóa đầu ra tensor/list/ndarray từ OmniVoice sang mảng 1D float32 [-1, 1]."""
    if isinstance(audio_obj, (list, tuple)):
        audio_obj = audio_obj[0]
    if hasattr(audio_obj, "detach"):
        arr = audio_obj.detach().float().cpu().numpy()
    else:
        arr = np.asarray(audio_obj, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1 if arr.shape[-1] <= 4 else 0)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    return np.clip(arr, -1.0, 1.0)


def _get_omnivoice_model(device_map: str, dtype: Any) -> Any:
    """Nạp OmniVoice một lần cho mỗi (thiết bị, dtype) trong tiến trình; lồng tiếng .srt dùng lại cho mọi câu."""
    key = (device_map, str(dtype))
    model = _OMNI_MODEL_CACHE.get(key)
    if model is None:
        from omnivoice import OmniVoice

        model = OmniVoice.from_pretrained(
            OMNIVOICE_REPO_ID,
            device_map=device_map,
            dtype=dtype,
        )
        _OMNI_MODEL_CACHE[key] = model
    return model


def synthesize_omnivoice_to_wav(
    text: str,
    output_wav_path: str | Path,
    speed: float = 1.0,
    voice_design: str = "",
    ref_audio_path: str | Path | None = None,
    ref_text: str = "",
    progress_cb: Callable[[int, str], None] | None = None,
) -> float:
    """Tổng hợp giọng nói bằng k2-fsa/OmniVoice (TTS / Clone / Voice Design), trả về thời lượng (giây)."""
    if not is_omnivoice_available():
        raise RuntimeError(
            "Chưa cài đặt đầy đủ OmniVoice. Vui lòng bấm nút 'Cài đặt' trên OmniVoice hoặc chạy: "
            "pip install omnivoice soundfile"
        )

    chunks = split_text_for_tts(text, max_chars=220)
    if not chunks:
        raise ValueError("Nội dung văn bản đầu vào đang trống.")

    ref_audio_str: str | None = None
    if ref_audio_path:
        rp = Path(ref_audio_path).expanduser().resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp âm thanh giọng mẫu: {rp}")
        ref_audio_str = str(rp)

    cache_dir = get_omnivoice_cache_dir()
    os.environ.setdefault("HF_HOME", str(cache_dir))

    device_map, dtype, free_gb = _choose_device_and_dtype()
    if progress_cb:
        dev_label = f"GPU CUDA ({dtype.__str__().replace('torch.', '')}, {free_gb:.1f}GB trống)" if device_map.startswith("cuda") else "CPU"
        progress_cb(12, f"Đang nạp mô hình OmniVoice trên {dev_label}...")

    import soundfile as sf

    model = _get_omnivoice_model(device_map, dtype)

    speed_val = max(0.5, min(2.0, float(speed or 1.0)))
    design_txt = (voice_design or "").strip()
    ref_txt_clean = (ref_text or "").strip()

    waves: list[np.ndarray] = []
    silence = np.zeros(int(DEFAULT_SAMPLE_RATE * 0.12), dtype=np.float32)

    total = len(chunks)
    for idx, chunk in enumerate(chunks):
        if progress_cb:
            pct = 35 + int(52 * idx / max(1, total))
            progress_cb(pct, f"Đang tạo giọng OmniVoice AI (đoạn {idx + 1}/{total})...")

        gen_kwargs: dict[str, Any] = {
            "text": chunk,
            "speed": speed_val,
        }
        if ref_audio_str:
            gen_kwargs["ref_audio"] = ref_audio_str
            if ref_txt_clean:
                gen_kwargs["ref_text"] = ref_txt_clean
        elif design_txt:
            gen_kwargs["instruct"] = design_txt

        audio_out = model.generate(**gen_kwargs)
        wav_arr = _to_mono_float32(audio_out)
        waves.append(wav_arr)
        if idx < total - 1:
            waves.append(silence)

    merged = np.concatenate(waves) if len(waves) > 1 else waves[0]
    out_path = Path(output_wav_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), merged, DEFAULT_SAMPLE_RATE, subtype="PCM_16")

    if progress_cb:
        progress_cb(92, "Đã tổng hợp xong âm thanh OmniVoice AI.")

    return float(len(merged)) / float(DEFAULT_SAMPLE_RATE)
