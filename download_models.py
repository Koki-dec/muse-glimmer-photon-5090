"""Download official Meta Muse Glimmer 1.5 NVFP4 target + DFlash-2 assistant weights (Apache 2.0)."""
import os
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MG_MODELS_DIR", str(ROOT / "models")))

REPOS = [
    ("meta-models/Muse-Glimmer-1.5-30B-NVFP4", MODELS_DIR / "Muse-Glimmer-1.5-30B-NVFP4"),
    ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", MODELS_DIR / "Muse-Glimmer-1.5-30B-NVFP4-assistant"),
]


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id, dst in REPOS:
        print(f"\n>>> Downloading {repo_id} -> {dst}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(dst),
        )
    print("\n[OK] Official model weights downloaded.")


if __name__ == "__main__":
    main()
