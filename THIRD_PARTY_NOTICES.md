# Third-Party Notices

1. **Meta Muse Glimmer 1.5 Model Weights (Not Included)**
   Official model weights are **not** redistributed in this repository.
   `setup.bat` / `download_models.py` download `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
   and `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` directly from HuggingFace
   under Meta's [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) and
   [Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).

2. **Draft Shortlist Binary (`engine/draft_shortlist_jaen_131072.bin`)**
   Contains a sorted list of 131,072 integer token IDs derived from Meta's
   `Muse-Glimmer-1.5-30B-NVFP4` `tokenizer.json` (Apache License 2.0).

3. **Python Dependencies (`requirements.txt`, Not Included)**
   Installed from PyPI into `.venv`: `huggingface_hub` (Apache 2.0),
   `tokenizers` (Apache 2.0), `jinja2` (BSD-3-Clause), `numpy` (BSD-3-Clause),
   and `Pillow` (MIT-CMU).

4. **NVIDIA CUDA Toolkit Runtime (Not Included)**
   NVIDIA CUDA runtime libraries (`cublasLt64_13.dll`, `cudart64_13.dll`, etc.)
   are **not** redistributed in this repository. Users install CUDA Toolkit 13.0+
   locally under NVIDIA's CUDA Toolkit EULA.
