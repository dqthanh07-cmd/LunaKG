"""
Quản lý Hồ sơ giọng mẫu (Voice Profiles 3–15s) và thư mục model cho LunaMedia Voice Studio.
- Lưu trữ cục bộ trong %LOCALAPPDATA%\\LunaMedia\\voice_profiles\\ (profiles.json UTF-8).
- Chống path traversal tuyệt đối khi nhận profile_id hoặc đường dẫn audio mẫu.
- Tự động chuẩn hóa audio mẫu sang WAV mono 24kHz PCM nếu có FFmpeg, hoặc sao chép an toàn.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import unicodedata
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
_SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def get_app_data_root() -> Path:
    """Trả về thư mục dữ liệu cục bộ của LunaMedia trên Windows (%LOCALAPPDATA%\\LunaMedia)."""
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return Path(local_app) / "LunaMedia"
    return Path.home() / ".local" / "share" / "LunaMedia"


def get_profiles_dir() -> Path:
    """Thư mục chứa profiles.json và các tệp audio mẫu."""
    path = get_app_data_root() / "voice_profiles"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    """Thư mục lưu mô hình giọng nói cục bộ (%LOCALAPPDATA%\\LunaMedia\\models\\voice)."""
    path = get_app_data_root() / "models" / "voice"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _profiles_index_path(profiles_dir: Path | None = None) -> Path:
    base = profiles_dir if profiles_dir is not None else get_profiles_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base / "profiles.json"


def _validate_safe_id(profile_id: str) -> str:
    pid = (profile_id or "").strip().lower()
    if not _SAFE_ID_RE.match(pid):
        raise ValueError(f"Mã hồ sơ giọng không hợp lệ: '{profile_id}'.")
    return pid


def _resolve_within_dir(base_dir: Path, candidate_name: str) -> Path:
    """Bảo vệ chống path traversal: bảo đảm tệp đích nằm hoàn toàn bên trong base_dir."""
    base_resolved = base_dir.resolve()
    target = (base_resolved / candidate_name).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise ValueError("Đường dẫn hồ sơ nằm ngoài phạm vi thư mục cho phép.")
    return target


def _slugify_name(name: str) -> str:
    norm = unicodedata.normalize("NFKD", name or "")
    ascii_only = norm.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")
    if not slug:
        slug = "voice"
    return slug[:32]


def _load_index(profiles_dir: Path | None = None) -> list[dict[str, Any]]:
    idx_path = _profiles_index_path(profiles_dir)
    if not idx_path.is_file():
        return []
    try:
        raw = json.loads(idx_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]
        if isinstance(raw, dict) and isinstance(raw.get("profiles"), list):
            return [item for item in raw["profiles"] if isinstance(item, dict)]
    except Exception:
        pass
    return []


def _save_index(entries: list[dict[str, Any]], profiles_dir: Path | None = None) -> None:
    idx_path = _profiles_index_path(profiles_dir)
    tmp_path = idx_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(idx_path)


def _probe_wav_duration(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return float(frames) / float(rate) if rate > 0 else 0.0
    except Exception:
        return 0.0


def _prepare_sample_audio(src_path: Path, dst_wav_path: Path) -> Path:
    """
    Chuẩn hóa tệp âm thanh mẫu sang WAV mono 24kHz PCM 16-bit (cắt tối đa 15s nếu quá dài).
    Nếu thiếu FFmpeg và tệp gốc là WAV thì sao chép trực tiếp.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-t",
            "15",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            str(dst_wav_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode == 0 and dst_wav_path.is_file() and dst_wav_path.stat().st_size > 100:
            dur = _probe_wav_duration(dst_wav_path)
            if dur < 0.8:
                dst_wav_path.unlink(missing_ok=True)
                raise ValueError("Tệp giọng mẫu quá ngắn (< 0.8 giây); vui lòng chọn đoạn 3–15 giây rõ tiếng.")
            return dst_wav_path
        err_txt = (res.stderr or "").strip()
        raise RuntimeError(f"Không thể chuẩn hóa tệp âm thanh mẫu bằng FFmpeg: {err_txt or 'lỗi không xác định'}")

    ext = src_path.suffix.lower()
    if ext == ".wav":
        shutil.copy2(src_path, dst_wav_path)
        dur = _probe_wav_duration(dst_wav_path)
        if dur > 0.0 and dur < 0.8:
            dst_wav_path.unlink(missing_ok=True)
            raise ValueError("Tệp giọng mẫu quá ngắn (< 0.8 giây); vui lòng chọn đoạn 3–15 giây rõ tiếng.")
        return dst_wav_path

    fallback_dst = dst_wav_path.with_suffix(ext)
    shutil.copy2(src_path, fallback_dst)
    return fallback_dst


def list_profiles(profiles_dir: Path | None = None) -> list[dict[str, Any]]:
    """Liệt kê các hồ sơ giọng mẫu hiện có (chỉ giữ mục có file tồn tại hoặc hợp lệ)."""
    base = profiles_dir if profiles_dir is not None else get_profiles_dir()
    base_resolved = base.resolve()
    entries = _load_index(base)
    out: list[dict[str, Any]] = []
    for item in entries:
        pid = str(item.get("id", "")).strip()
        if not _SAFE_ID_RE.match(pid):
            continue
        audio_raw = str(item.get("audio_path", "")).strip()
        audio_ok = False
        if audio_raw:
            try:
                resolved = Path(audio_raw).resolve()
                audio_ok = resolved.is_relative_to(base_resolved) and resolved.is_file()
            except OSError:
                audio_ok = False
        if not audio_ok:
            continue
        out.append(
            {
                "id": pid,
                "name": str(item.get("name", pid)),
                "audio_path": str(Path(audio_raw).resolve()),
                "ref_text": str(item.get("ref_text", "") or ""),
                "language": str(item.get("language", "vi") or "vi"),
                "created_at": str(item.get("created_at", "")),
            }
        )
    return out


def save_profile(
    name: str,
    ref_audio_path: str | Path,
    ref_text: str = "",
    language: str = "vi",
    profiles_dir: Path | None = None,
) -> dict[str, Any]:
    """Lưu mới hồ sơ giọng mẫu 3–15s vào thư mục hồ sơ cục bộ."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Tên hồ sơ giọng không được để trống.")
    if len(clean_name) > 80:
        clean_name = clean_name[:80].strip()

    src_path = Path(ref_audio_path).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp âm thanh mẫu: {src_path}")
    if src_path.suffix.lower() not in _ALLOWED_AUDIO_EXTS:
        raise ValueError(
            f"Định dạng âm thanh mẫu không hỗ trợ ({src_path.suffix}); "
            "hỗ trợ .wav, .mp3, .m4a, .flac, .ogg."
        )

    base = profiles_dir if profiles_dir is not None else get_profiles_dir()
    base.mkdir(parents=True, exist_ok=True)

    pid = _validate_safe_id(f"{_slugify_name(clean_name)}-{uuid.uuid4().hex[:6]}")
    dst_wav = _resolve_within_dir(base, f"{pid}.wav")
    final_audio = _prepare_sample_audio(src_path, dst_wav)

    profile = {
        "id": pid,
        "name": clean_name,
        "audio_path": str(final_audio.resolve()),
        "ref_text": (ref_text or "").strip(),
        "language": (language or "vi").strip() or "vi",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    entries = list_profiles(base)
    entries.insert(0, profile)
    _save_index(entries, base)
    return profile


def delete_profile(profile_id: str, profiles_dir: Path | None = None) -> bool:
    """Xóa hồ sơ giọng mẫu theo ID an toàn (chỉ xóa file bên trong thư mục hồ sơ)."""
    pid = _validate_safe_id(profile_id)
    base = profiles_dir if profiles_dir is not None else get_profiles_dir()
    base_resolved = base.resolve()
    entries = _load_index(base)

    new_entries: list[dict[str, Any]] = []
    removed = False
    for item in entries:
        if str(item.get("id", "")).strip() == pid:
            removed = True
            audio_raw = str(item.get("audio_path", "")).strip()
            if audio_raw:
                try:
                    target = Path(audio_raw).resolve()
                    if target.is_relative_to(base_resolved) and target.is_file():
                        target.unlink(missing_ok=True)
                except OSError:
                    pass
        else:
            new_entries.append(item)

    if not removed:
        raise FileNotFoundError(f"Không tìm thấy hồ sơ giọng với mã: {pid}")

    _save_index(new_entries, base)
    return True
