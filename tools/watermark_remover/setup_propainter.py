"""
Script cài đặt và chuẩn bị môi trường ProPainter tự động cho Windows.
- Kiểm tra Python, PyTorch, CUDA (GPU NVIDIA RTX 3050).
- Tự động tìm và dùng chung thư mục ProPainter (tránh tải trùng lặp khi chạy từ bin/Debug hoặc bin/Release).
- Clone repo ProPainter nếu chưa có.
- Tự động kiểm tra tính toàn vẹn (kích thước tối thiểu + định dạng nén zip / PyTorch checkpoint)
  và tải an toàn qua tệp tạm (.part) cho 3 weights:
  ProPainter.pth, recurrent_flow_completion.pth, raft-things.pth.
"""

import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from importlib.util import find_spec
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent

WEIGHT_URLS = {
    "ProPainter.pth": "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth",
    "recurrent_flow_completion.pth": "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth",
    "raft-things.pth": "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth",
}

WEIGHT_MIN_SIZES = {
    "ProPainter.pth": 150_000_000,
    "recurrent_flow_completion.pth": 20_000_000,
    "raft-things.pth": 21_000_000,
}

# raft-things.pth và recurrent_flow_completion.pth là PyTorch zip archive chuẩn;
# ProPainter.pth bản phát hành gốc v0.1.0 có thể ở định dạng zip hoặc legacy PyTorch pickle.
WEIGHT_REQUIRE_ZIP = {
    "ProPainter.pth": False,
    "recurrent_flow_completion.pth": True,
    "raft-things.pth": True,
}


def log(msg):
    print(f"[ProPainter Setup] {msg}", flush=True)


def get_candidate_propainter_dirs(base_dir=None):
    """Trả về danh sách các thư mục ProPainter ứng viên theo thứ tự ưu tiên."""
    anchor = Path(base_dir).resolve() if base_dir else BASE_DIR
    candidates = []

    env_dir = os.environ.get("LUNAMEDIA_PROPAINTER_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    candidates.append(anchor / "ProPainter")

    for parent in anchor.parents:
        candidates.append(parent / "tools" / "watermark_remover" / "ProPainter")
        candidates.append(parent / "ProPainter")

    local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
    if local_appdata:
        candidates.append(
            Path(local_appdata) / "Programs" / "LunaMedia" / "tools" / "watermark_remover" / "ProPainter"
        )

    unique = []
    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        key = str(resolved).lower()
        if key not in seen:
            seen.add(key)
            unique.append(resolved)
    return unique


def is_valid_weight_file(weight_path, filename=None):
    """
    Kiểm tra tệp trọng số (.pth) tồn tại, đạt kích thước tối thiểu và không bị hỏng định dạng zip/pickle.
    """
    path = Path(weight_path)
    name = filename or path.name
    min_size = WEIGHT_MIN_SIZES.get(name, 1_000_000)
    require_zip = WEIGHT_REQUIRE_ZIP.get(name, True)

    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size < min_size:
            return False

        with path.open("rb") as f:
            header = f.read(4)

        is_zip = zipfile.is_zipfile(path)
        if require_zip or header.startswith(b"PK"):
            return is_zip

        if is_zip:
            return True

        # Định dạng legacy PyTorch serialization (ProPainter.pth v0.1.0 có PyTorch magic number ở đầu)
        if header.startswith(b"\x80\x02"):
            with path.open("rb") as f:
                magic = f.read(15)
            return magic.startswith(b"\x80\x02\x8a\nl\xfc\x9cF")

        return False
    except OSError:
        return False


def has_all_valid_weights(propainter_dir):
    weights_dir = Path(propainter_dir) / "weights"
    return all(
        is_valid_weight_file(weights_dir / name, name)
        for name in WEIGHT_URLS
    )


def resolve_propainter_dir(base_dir=None):
    """
    Chọn thư mục ProPainter dùng chung tốt nhất:
    1. Nếu LUNAMEDIA_PROPAINTER_DIR được đặt và có inference_propainter.py + đủ weights hợp lệ -> dùng ngay.
    2. Ưu tiên thư mục ứng viên đã có sẵn inference_propainter.py và đủ weights hợp lệ.
    3. Tiếp theo ưu tiên thư mục ứng viên đã có sẵn inference_propainter.py.
    4. Fallback về LUNAMEDIA_PROPAINTER_DIR (nếu có) hoặc BASE_DIR / 'ProPainter'.
    """
    anchor = Path(base_dir).resolve() if base_dir else BASE_DIR
    candidates = get_candidate_propainter_dirs(anchor)

    for candidate in candidates:
        if (candidate / "inference_propainter.py").is_file() and has_all_valid_weights(candidate):
            return candidate

    for candidate in candidates:
        if (candidate / "inference_propainter.py").is_file():
            return candidate

    env_dir = os.environ.get("LUNAMEDIA_PROPAINTER_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()

    return anchor / "ProPainter"


PROPAINTER_DIR = resolve_propainter_dir()
WEIGHTS_DIR = PROPAINTER_DIR / "weights"


def check_python_environment():
    log(f"Phiên bản Python: {sys.version.split()[0]}")
    try:
        import torch
        log(f"PyTorch version: {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        log(f"CUDA Available: {cuda_available}")
        if cuda_available:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            log(f"Thiết bị GPU: {torch.cuda.get_device_name(0)} (VRAM: {vram_gb:.1f} GB)")
        else:
            log("Cảnh báo: CUDA chưa khả dụng trong môi trường PyTorch hiện tại. Sẽ chạy bằng CPU (chậm hơn GPU).")
    except ImportError as exc:
        raise RuntimeError(
            "Python hiện tại chưa có PyTorch. Hãy cài các thư viện trong "
            f"'{BASE_DIR / 'requirements.txt'}' bằng đúng Python đang chạy ứng dụng "
            f"(ví dụ: {sys.executable} -m pip install -r requirements.txt), rồi thử lại."
        ) from exc

    required_modules = (
        "torchvision", "av", "addict", "future", "numpy", "scipy", "cv2",
        "matplotlib", "skimage", "imageio", "einops", "timm", "tqdm", "PIL",
        "yaml", "requests",
    )
    missing = [module for module in required_modules if find_spec(module) is None]
    if missing:
        raise RuntimeError(
            "Python còn thiếu thư viện ProPainter: " + ", ".join(missing) + ". "
            f"Cài bằng: {sys.executable} -m pip install -r "
            f"\"{BASE_DIR / 'requirements.txt'}\""
        )


def clone_propainter(propainter_dir=None):
    target_dir = Path(propainter_dir) if propainter_dir else resolve_propainter_dir()
    inference_file = target_dir / "inference_propainter.py"
    if not inference_file.exists():
        log(f"Đang clone kho mã nguồn ProPainter từ GitHub vào {target_dir}...")
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["git", "clone", "--depth", "1", "https://github.com/sczhou/ProPainter.git", str(target_dir)]
        subprocess.run(cmd, check=True)
        log("Clone ProPainter thành công!")
    else:
        log(f"Kho mã nguồn ProPainter đã tồn tại tại {target_dir}")
    return target_dir


def find_valid_local_weight_copy(filename, exclude_path):
    """Tìm bản sao hợp lệ của weight trên đĩa (trong các thư mục ứng viên) trước khi tải lại từ mạng."""
    exclude_resolved = Path(exclude_path).resolve()
    for candidate_dir in get_candidate_propainter_dirs():
        candidate_weight = (candidate_dir / "weights" / filename).resolve()
        if candidate_weight == exclude_resolved:
            continue
        if is_valid_weight_file(candidate_weight, filename):
            return candidate_weight
    return None


def download_weights(propainter_dir=None):
    target_dir = Path(propainter_dir) if propainter_dir else resolve_propainter_dir()
    weights_dir = target_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in WEIGHT_URLS.items():
        dest = weights_dir / filename
        if is_valid_weight_file(dest, filename):
            log(f"Đã xác minh weight hợp lệ: {filename} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            continue

        if dest.exists():
            log(
                f"Phát hiện tệp weight bị lỗi hoặc chưa hoàn chỉnh: {filename} "
                f"({dest.stat().st_size / (1024 * 1024):.1f} MB). Đang khôi phục..."
            )

        part_path = weights_dir / f"{filename}.part"
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass

        # Thử khôi phục từ bản sao hợp lệ sẵn có trên máy trước khi tải qua mạng
        local_copy = find_valid_local_weight_copy(filename, dest)
        if local_copy is not None:
            log(f"Sao chép {filename} từ kho cục bộ đã xác minh: {local_copy}")
            shutil.copy2(local_copy, part_path)
            if is_valid_weight_file(part_path, filename):
                os.replace(part_path, dest)
                log(f"Khôi phục thành công {filename} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
                continue
            try:
                part_path.unlink()
            except OSError:
                pass

        log(f"Đang tải model weight: {filename}...")
        try:
            def progress(count, block_size, total_size):
                if total_size > 0:
                    percent = min(100, int(count * block_size * 100 / total_size))
                    downloaded_mb = count * block_size / (1024 * 1024)
                    total_mb = total_size / (1024 * 1024)
                    sys.stdout.write(
                        f"\r  -> Tiến độ tải {filename}: {percent}% ({downloaded_mb:.1f} MB / {total_mb:.1f} MB)"
                    )
                    sys.stdout.flush()

            urllib.request.urlretrieve(url, str(part_path), reporthook=progress)
            print()

            if not is_valid_weight_file(part_path, filename):
                raise RuntimeError(
                    f"Tệp {filename} tải về không vượt qua kiểm tra tính toàn vẹn "
                    f"(zipfile={zipfile.is_zipfile(part_path)}, size={part_path.stat().st_size if part_path.exists() else 0})."
                )

            os.replace(part_path, dest)
            log(f"Tải và xác minh thành công {filename} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        except Exception as e:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            log(f"Lỗi khi tải {filename}: {e}")
            log(f"Bạn có thể tải thủ công tại: {url} và đặt vào thư mục: {weights_dir}")
            raise


def ensure_propainter_ready(base_dir=None):
    """Đảm bảo mã nguồn và cả 3 tệp trọng số của ProPainter đều sẵn sàng và hợp lệ."""
    global PROPAINTER_DIR, WEIGHTS_DIR
    PROPAINTER_DIR = resolve_propainter_dir(base_dir)
    WEIGHTS_DIR = PROPAINTER_DIR / "weights"
    clone_propainter(PROPAINTER_DIR)
    download_weights(PROPAINTER_DIR)
    return PROPAINTER_DIR


def main():
    print("=" * 60)
    print("    CHUẨN BỊ MÔI TRƯỜNG PROPAINTER WATERMARK REMOVER")
    print("=" * 60)
    check_python_environment()
    propainter_dir = ensure_propainter_ready()
    print("=" * 60)
    log(f"Thư mục ProPainter: {propainter_dir}")
    log("Hoàn tất thiết lập! Bạn có thể chạy clean_watermark.py để xóa watermark video.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"Không thể chuẩn bị ProPainter: {exc}")
        sys.exit(1)
