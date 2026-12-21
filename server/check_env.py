"""Preflight hardware & toolchain check for Muse Glimmer 1.5 PHOTON-gamma (RTX 5090)."""
import ctypes
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, errors="replace").strip()
    except Exception:
        return ""


def get_ram_gb():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / (1024 ** 3)
    return 0.0


def _is_cuda_13_plus(text: str) -> bool:
    return bool(re.search(r"release\s+(1[3-9]|[2-9]\d)\.", text or ""))


def _find_vs2022() -> str:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        p = run([str(vswhere), "-latest", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])
        if p and (Path(p) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").exists():
            return str(Path(p) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat")
    for base in (os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", "")):
        if not base:
            continue
        for ed in ("BuildTools", "Community", "Professional", "Enterprise"):
            cand = Path(base) / "Microsoft Visual Studio" / "2022" / ed / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.exists():
                return str(cand)
    return ""


def main():
    ok = True
    print("=== Hardware & Environment Check ===")
    if sys.version_info < (3, 10):
        print(f"[ERROR] Python 3.10+ required (found {sys.version.split()[0]}).")
        sys.exit(1)
    print(f"Python: {sys.version.split()[0]} (OK)")

    gpu_out = run(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version,power.limit", "--format=csv,noheader"])
    if not gpu_out:
        print("[ERROR] nvidia-smi not found. Install an NVIDIA driver for RTX 5090.")
        sys.exit(1)
    lines = [ln.strip() for ln in gpu_out.splitlines() if ln.strip()]
    matched_idx = None
    for ln in lines:
        print(f"GPU: {ln}")
        parts = [x.strip() for x in ln.split(",")]
        idx = parts[0] if len(parts) > 0 else "0"
        vram_mb = int(parts[2].split()[0]) if len(parts) > 2 else 0
        cc = parts[3] if len(parts) > 3 else ""
        if cc == "12.0" and vram_mb >= 30000 and matched_idx is None:
            matched_idx = idx
    if matched_idx is None:
        print("[WARN] No Desktop RTX 5090 (32GB, sm_120a / compute_cap 12.0) detected.")
        print("       1M ctx requires ~29.2 GiB VRAM on sm_120a; laptop RTX 5090 (24GB) and RTX 4090/5080 are NOT supported.")
        ok = False
    elif matched_idx != "0":
        print(f"[NOTE] Compatible RTX 5090 is GPU index {matched_idx}. Set CUDA_VISIBLE_DEVICES={matched_idx} before start.bat.")

    ram_gb = get_ram_gb()
    print(f"RAM: {ram_gb:.1f} GiB" + (" (OK)" if ram_gb >= 30 else " [WARN: 32 GiB+ recommended for safetensors mmap]"))

    root = Path(__file__).resolve().parent.parent
    disk = shutil.disk_usage(root)
    free_gb = disk.free / (1024 ** 3)
    print(f"Disk free ({root.drive or root}): {free_gb:.1f} GiB" + (" (OK)" if free_gb >= 25 else " [WARN: need ~25 GiB free for model downloads]"))

    cuda_env = os.environ.get("CUDA_PATH", "").strip()
    env_nvcc = Path(cuda_env) / "bin" / "nvcc.exe" if cuda_env else None
    nvcc_env_out = run([str(env_nvcc), "--version"]) if env_nvcc and env_nvcc.exists() else ""
    nvcc_out = run(["nvcc", "--version"])
    tk_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    v13_dirs = sorted(list(tk_root.glob("v1[3-9]*")), reverse=True) if tk_root.is_dir() else []
    if _is_cuda_13_plus(nvcc_env_out):
        ver_line = [ln for ln in nvcc_env_out.splitlines() if "release" in ln.lower()]
        print(f"CUDA Toolkit (CUDA_PATH): {ver_line[0] if ver_line else nvcc_env_out.splitlines()[-1]}")
    elif nvcc_out:
        ver_line = [ln for ln in nvcc_out.splitlines() if "release" in ln.lower()]
        txt = ver_line[0] if ver_line else nvcc_out.splitlines()[-1]
        print(f"CUDA Toolkit (PATH): {txt}")
        if not _is_cuda_13_plus(txt) and not v13_dirs:
            print("[WARN] CUDA 13.0+ is required for sm_120a NVFP4. Install CUDA Toolkit 13.0+ or set CUDA_PATH.")
            ok = False
    elif v13_dirs:
        print(f"CUDA Toolkit: found {v13_dirs[0]} (not in PATH; build.bat will auto-select it)")
    else:
        print("[WARN] CUDA Toolkit 13.0+ not found in PATH or Program Files (required for nvcc & cublasLt64_13.dll).")
        ok = False

    has_prebuilt = (root / "bin" / "muse-glimmer-engine.exe").exists()
    vs_path = _find_vs2022()
    if vs_path:
        print(f"MSVC Build Tools: {vs_path}")
    elif has_prebuilt:
        print("MSVC Build Tools: not found (OK because bin\\muse-glimmer-engine.exe is already present)")
    else:
        print("[WARN] Visual Studio 2022 C++ Build Tools (vcvars64.bat) not found (required to compile from source).")
        ok = False

    if not ok:
        print("\n[NOTE] Environment check flagged warnings above. Continue only if you know what you're doing.")
        sys.exit(2)
    print("\n[OK] Environment looks ready for Desktop RTX 5090 (32GB)!")


if __name__ == "__main__":
    main()
