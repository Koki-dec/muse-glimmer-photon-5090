# Muse Glimmer 1.5 PHOTON-γ (RTX 5090 Engine)

Desktop **RTX 5090 (32GB)** 向けの自作 `sm_120a` CUDA 推論エンジンです。
Meta 公式 QAD 版 **`Muse-Glimmer-1.5-30B-NVFP4`**（Apache 2.0）＋ **`DFlash-2` 投機デコード**＋独自実装 **`PHOTON-γ` KV キャッシュ圧縮**により、**単一 GPU で 1,048,576（1M）コンテキスト・画像入力（Vision）・Tool Calling・OpenAI 互換 API** を動かします。

---

## 動作要件（重要）

**RTX 5090 でも「デスクトップ版 32GB」必須です。** ノート PC 版 RTX 5090（24GB）や RTX 5080 / 4090 以前では動きません。

| 項目 | 要件 |
|---|---|
| **GPU** | **Desktop NVIDIA GeForce RTX 5090 (32GB, `sm_120a`)** ※ Laptop 24GB 非対応 |
| **OS** | **Windows 10 / 11 (64bit)**（Win32 mmap / `.bat` 構成・日本語/空白パス対応） |
| **システム RAM** | **32 GB 以上推奨**（17GB safetensors の mmap 読込用） |
| **SSD 空き** | **約 25 GB 以上**（公式モデル約 19 GB + ビルド成果物） |
| **CPU** | AVX2 対応の 64bit CPU |
| **ドライバ / CUDA** | CUDA 13.0+ 対応ドライバ ＋ **CUDA Toolkit 13.0+**（`cublasLt64_13.dll` 必須） |
| **コンパイラ** | **Visual Studio 2022 Build Tools**（"C++ によるデスクトップ開発"） |
| **Python** | **Python 3.10〜3.12**（PATH 登録済み） |
| **電力制限** | `450 W` 制限でも定格 `575 W` でも動作（下記実測は **`448.5 W`** 制限下） |

*※ 事前ビルド済み `bin\muse-glimmer-engine.exe` を GitHub Releases に置く場合、利用者は VS2022 なしで実行できます（ただし CUDA 13.0+ ランタイム DLL は別途インストールが必要です。NVIDIA のライセンス上、本リポジトリには CUDA DLL を同梱していません）。*

---

## クイックスタート（Windows）

1. **`setup.bat` をダブルクリック**
   - Python / GPU / VRAM / RAM / SSD 空き / CUDA 13+ / VS2022 を事前チェック
   - `.venv` 作成・Python パッケージ導入
   - HuggingFace から Meta 公式重み（`Muse-Glimmer-1.5-30B-NVFP4` と `-assistant`、計約 19 GB・ログイン不要）を自動ダウンロード
   - `build.bat` を自動実行し `bin\muse-glimmer-engine.exe` を生成
2. **`start.bat` をダブルクリック**
   - `http://127.0.0.1:8000/v1` で OpenAI 互換 API が起動（停止は `stop.bat` またはウィンドウを閉じる）

### 動作確認（PowerShell / コマンドプロンプト両対応）

```bat
curl.exe http://127.0.0.1:8000/health
curl.exe http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"glimmer_1_5\",\"messages\":[{\"role\":\"user\",\"content\":\"こんにちは！1文で自己紹介して。\"}],\"max_tokens\":256}"
```

Python（`openai` SDK）から接続する場合：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="glimmer_1_5",
    messages=[{"role": "user", "content": "CUDA とは何ですか？1文で教えて。"}],
    temperature=0.0,
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

### 環境変数（任意）

| 変数 | 既定値 | 意味 |
|---|---|---|
| `MG_HOST` / `MG_PORT` | `127.0.0.1` / `8000` | 待受アドレス・ポート |
| `MG_ALLOW_REMOTE` | `0` | `1` にすると localhost 以外からの接続を許可（自己責任） |
| `MG_CORS_ANY` | `0` | 既定は `localhost` / `127.0.0.1` / `::1` のみ CORS 許可（`Origin: null` も遮断） |
| `MG_ALLOW_LOCAL_IMAGE_PATH` | `0` | 既定は `data:` / 公開 `http(s)://` 画像のみ許可（プライベートIP・ローカルパス遮断） |
| `MG_CTX` | `1048576` | 最大コンテキスト長（VRAM 節約したい場合は `262144` 等） |
| `MG_PF_CHUNK` | `2688` | プレフィルチャンク（対応値: `512, 1024, 1280, 2048, 2560, 2688`） |
| `MG_PHOTON_TOP_BLK` | `512` | Global 13 層で選択する上位ブロック数（最大 `512`、1 ブロック = 16 tok） |
| `MG_MODEL_DIR` / `MG_ASST_DIR` | `models\...` | モデル格納先の上書き |
| `MG_CUDA_BIN` | 自動検出 | CUDA 13+ の `bin\x64` を明示指定 |

---

## 実測ベンチマーク（公式標準モデル・Desktop RTX 5090・`448.5 W`・1M ctx）

すべて本リポジトリのリリースバイナリ（`bin\muse-glimmer-engine.exe`）＋ Meta 公式 `Muse-Glimmer-1.5-30B-NVFP4`（無改変）＋ `1,048,576` ctx 設定での実測値です。
- **ロード時間**: `5.66秒`（サーバー READY まで約 `7.7秒`）
- **VRAM 使用量**: `29.04 GiB` 使用 / `2.78 GiB` 空き（32GB RTX 5090・デスクトップ描画込み）
- *※ 計測環境は 12V-2x6 安全配慮のため電力上限 **`448.5 W`** 制限下です。定格 `575 W` 時はさらに伸びる見込み（未実測）。*

### Prefill（入力読込）

| 入力長 | 速度 | 所要時間 | 針探索（NIAH） |
|---|---:|---:|:---:|
| 26K（初回・探索込み*） | `12,225 t/s` | `2.15秒` | 正解（1/1） |
| 26K（定常） | **`13,280 t/s`** | `1.98秒` | 正解（1/1） |
| 88K | `12,740 t/s` | `6.91秒` | 正解（1/1） |
| 131K | `13,117 t/s` | `9.99秒` | 正解（1/1） |
| 262K | **`12,995 t/s`** | `20.18秒` | 正解（1/1） |

*\*初回のみ `cuBLASLt` アルゴリズム探索が走ります（約 0.17 秒）。26K〜262K の全 5 ケースで日本語＋英数字コードの針探索 **5/5（100%）** を確認。*

### 長文の精度（2026-12-22 計測）

| 入力長 | 10 件まとめて検索 | 20 件列挙（F1） | 変数を 5 段たどる |
|---|---:|---:|---:|
| 本エンジン 8K | `100%` | `100%` | `100%` |
| 本エンジン 32K | `98%` | `100%` | `100%` |
| 本エンジン 100K | `77%` | `97%` | `100%` |
| 本エンジン 250K | `58%` | `82%` | `50%` |
| 本エンジン 1M | `65%` | `33%` | `100%` |
| Basalt 0.10.0 100K（fp16 KV） | `100%` | `100%` | `100%` |
| Basalt 0.10.0 250K（fp16 KV） | `100%` | `100%` | `100%` |

*同じ PC・同じ問題・greedy。各長さ 1〜3 文書の小規模テストです。150 行の票を数える集計問題も試しましたが、本エンジンは出力上限 2,500 tok まで考え続けて未回答になることが多く、思考量の制御が Basalt と異なり公平に比べられないため表から除いています。Basalt は 100K・250K とも全問正解で、本エンジンは KV の近似圧縮のため長くなるほど複数情報の検索・列挙の精度が落ちます。長文で正確さが必要な用途には向きません。*

*以前の版には、会話の続きや同じ文書への再質問で直近の文脈が壊れる不具合がありました（SWA リングの上書き）。この版で修正済みです。上の速度表は修正前の計測で、修正後は 1 回の再計測で概ね 2〜7% 低い値でした。*

### 短い入力の Prefill（2026-12-22 更新）

512 トークンに満たない端数を `32 / 16 / 1` トークンずつ処理していたのを、`128 / 256 / 384 / 512` に揃えた 1 回のパスにまとめました（埋め草の行は KV キャッシュに書き込みません）。

| 入力長 | 更新前 | 更新後 |
|---|---:|---:|
| 111 tok | `238 ms` | **`16 ms`** |
| 173 tok | `242 ms` | **`23 ms`** |
| 511 tok | `439 ms` | **`43 ms`** |
| 3,199 tok | `673 ms` | **`237 ms`** |

*端数にも高速パスの近似（下記「正直な開示」）がかかるため、出力は更新前と完全には一致しません。次トークン予測 790 問の正答率は更新前 `69.1%`・更新後 `68.4%` で、統計的に有意な差は見つかっていません。*

### Basalt / `muse-inference` との比較（同じ PC・同じ質問）

| 項目 | 本エンジン | Basalt 0.10.0 | `muse-inference` 0.1.0rc6 |
|---|---:|---:|---:|
| TTFT 220 tok | **`30 ms`** | `71 ms` | `60 ms` |
| Prefill 3K | **`12,480`** | `10,890` | `7,420` |
| Prefill 8K | **`13,180`** | `11,430` | `7,080` |
| Prefill 30K | **`13,150`** | `10,310` | – |
| Prefill 100K | **`13,100`** | `7,260` | – |
| Decode コード | **`421`** | `388` | `285` |
| Decode 英語 | **`264`** | `248` | `176` |
| Decode 日本語 | `171` | **`175`** | `124` |
| Decode JSON | `809` | **`912`** | – |
| Decode コード @100K ctx | **`292`** | `145` | – |
| Decode 英語 @100K ctx | **`225`** | `106` | – |

*2026-12-22 計測。単位は t/s（TTFT のみ ms）、太字は各行の最速。RTX 5090（`448.5 W` 制限）、1 リクエストずつ、greedy、全て NVFP4 ＋ DFlash-2。JSON 以外は HTTP 経由で、Prefill は入力 tok 数 ÷ 最初の 1 トークンまでの時間（中央値）。Decode は各 6 問 × 400 tok、`@100K ctx` は 1 問 × 500 tok × 2 回。JSON は [Basalt](https://github.com/jesdga95/basalt) 付属の `struct` を各エンジンで直接実行した値で、出力長は異なります（本エンジン 6,219 tok、Basalt 7,456 tok）。*

*Basalt は公式 pack・Windows で、KV `fp16`（262K ctx）と `nvfp4`（1M ctx）の速いほうを掲載（JSON と `@100K ctx` は `fp16` のみ）。`muse-inference` は WSL2・49K ctx で、30K 以上はこの PC では VRAM 不足とみられ除外、JSON は未計測です。本エンジンは KV キャッシュを圧縮する近似方式のため、出力は他と同一ではありません。Basalt の `fp16` KV にはこの近似がなく、長文の精度は Basalt のほうが上です（「長文の精度」参照）。*

### 他エンジンの公表値との比較（Prefill・t/s・参考）

| エンジン | 512 | 2K | 8K | 32K | 128K |
|---|---:|---:|---:|---:|---:|
| 本エンジン | `12,100` | `13,300` | `13,600` | **`13,500`** | **`13,400`** |
| [mengine](https://github.com/satellitedown/mengine)（既定は改変版の重み） | **`13,589`** | `16,364` | `15,445` | `12,562` | — |
| [surya501/muse-glimmer-5090](https://github.com/surya501/muse-glimmer-5090) | `11,119` | `16,101` | **`15,743`** | — | — |
| [glimmer-rs-5090](https://github.com/jbrower95/glimmer-rs-5090) | — | **`17,730`** | — | — | — |
| [vLLM 改（mxfp0）](https://github.com/mxfp0/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090) | — | — | — | `10,829` | `9,079`（105K） |
| [Meta 公式の公称値](https://research.meta.ai/blog/muse-glimmer-1-5)（NVFP4） | `10,400` | `12,900` | `11,600` | `10,000` | `6,800` |

*本エンジン以外は各プロジェクトの公表値で、環境・電力・測り方は揃っていません。短〜中程度の入力では `mengine`・`surya501`・`glimmer-rs` のほうが速く（`glimmer-rs` は 262K で `5,414 t/s` と公表）、本エンジンは KV キャッシュを圧縮する代わりに長文で速度が落ちにくいのが特徴です。*

### Decode（出力生成・`DFlash-2` Tree M=48 + Prompt Lookup）

| タスク | 速度 | 備考 |
|---|---:|---|
| 日本語（自由解説・短文） | `214 t/s` | 255 tok 連続生成 |
| 英語（技術解説・短文） | `212 t/s` | 255 tok 連続生成 |
| コードリファクタリング | `391 t/s` | Prompt Lookup 併用 |
| Python コード生成（LRU キャッシュ） | **`581 t/s`** | DFlash-2 Tree 平均 9.4 tok/round |
| 長文 NIAH 回答（26K〜262K） | `379〜511 t/s` | 262K 時 `507 t/s` |
| Tool Calling / Vision（API 経由） | `516〜577 t/s` | Vision エンコード `0.64秒`（画像読込時のみ一時VRAM確保） |

---

## 仕組みと精度上の注意点（正直な開示）

本エンジンは以下 3 つの技術で速度と 1M ctx を両立しています。

1. **Meta 公式 QAD 版 NVFP4 重み**（再量子化ゼロ・`cuBLASLt NVFP4` 原生レイアウトでゼロ unpack 保持。Meta 公式モデルカード記載の BF16 対比平均精度低下は `-1.3%`＝約 `98.7%` 維持）
2. **`PHOTON-γ` KV キャッシュ圧縮**（Global 13 層に Softmax シフト不変 Key Centering + 直交 Hadamard 回転 + ガウス Lloyd-Max 量子化 `TQ4-K (4bit) / TQ3-V (3bit)` + 先頭 4 / 直近 64 tok の BF16 厳密保護 + Block-Mean 2 段縦スキャン、Local SWA 39 層は BF16）
3. **`DFlash-2` 投機的デコード（Tree M=48 + 131K JA+EN+Code Shortlist）＋ Prompt Lookup**（目標モデルの厳密検証あり。Shortlist はドラフト生成ヘッドのみに使い、最終検証は常に全 202,048 語彙で行うため、Shortlist 外の希少語でも精度劣化はありません）

**完全無劣化（BF16 公式リファレンスとビット完全一致）ではありません。** 次の近似を含みます。
- **Global 13 層 KV 圧縮（prefill / decode 共通）**：`TQ4-K / TQ3-V` 量子化 ＋ 上位 `512` ブロック（約 `8,192` tok）選択。全トークンに薄く分散した情報を一括集計するタスクではフル KV より落ちる可能性があります。
- **Attention 入力の W4A4 化**：公式レシピでは `qkvg` / `o` 入力は BF16（W4A16）ですが、本エンジンでは動的 NVFP4（W4A4）にしています。
- **実行ごとの揺れ**：temperature 0 でも、同じ入力の出力が途中から変わることがあります（48 tok の継続 30 件で、2 回の実行が全文一致したのは 14 件。最初の 1 tok は 30/30 一致）。
- **プレフィル高速化近似（prefill 専用）**：Attention 内 FP8 E4M3 化＋`ex2.approx`、`BF16` 残差、`M=2688` チャンク共有ブロック選択。
- **実測済みの整合性**：BF16 Attention 参照（`v3`）との比較では短文 3 タスク（日本語・英語・Python）で **`768/768` トークン（100%）完全一致**、日本語長文 NIAH（`26K / 88K / 131K / 262K`）で **`5/5`（100%）** 正確抽出、HumanEval40（768 tok 上限）で **`85.0%`（34/40, 平均 447 t/s）** を確認済みです。長文全体の PPL や RULER 系集計ベンチは未計測です。

---

## 謝辞・参考文献・ライセンス

### ライセンス構成

- **本リポジトリのソースコード**: **MIT License**（[LICENSE](LICENSE) / 第三者ライセンス表記: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。
- **同梱バイナリ `engine/draft_shortlist_jaen_131072.bin`**: Meta の `Muse-Glimmer-1.5-30B-NVFP4` に含まれる `tokenizer.json`（**Apache 2.0**）から抽出した 131,072 件のトークン ID リストです（`server/build_shortlist.py` で再生成可能）。
- **モデル重み（本リポジトリ非同梱）**: `setup.bat` / `download_models.py` が HuggingFace から利用者の環境へ直接ダウンロードします。Meta の **Apache 2.0 License** および [**Muse Glimmer Usage Policy**](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) に従ってください。
- **Python 依存ライブラリ（`requirements.txt`・非同梱）**: `huggingface_hub` (Apache 2.0), `tokenizers` (Apache 2.0), `jinja2` (BSD-3-Clause), `numpy` (BSD-3-Clause), `Pillow` (MIT-CMU)。
- **NVIDIA CUDA ライブラリ（非同梱）**: 実行時に利用者 PC の CUDA Toolkit 13.0+（NVIDIA CUDA Toolkit EULA）を使用します。

### 独自実装と元研究の関係

- `PHOTON-γ` は、**PHOTON（ACL 2026）** の縦方向・多解像度コンテキストスキャンの発想と、**TurboQuant（ICLR 2026 / arXiv:2504.19874）** のランダム Hadamard 回転＋ガウス Lloyd-Max スカラー量子化（第 1 段、QJL 1-bit 残差なし）の発想を組み合わせ、Softmax シフト不変 Key Centering と BF16 Exact-Edge 保護を加えた**再学習ゼロの独自クリーンルーム実装**です（富士通・理研・Google 等の公式実装ではありません）。
- 投機的デコードには **DFlash / DFlash-2** アーキテクチャおよび Meta 公式 assistant 重み（Apache 2.0）を使用しています。

### 参考文献 / References

- **PHOTON**: Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, and Akira Sakai. 2026. *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*. Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026), [`2026.acl-long.1778`](https://aclanthology.org/2026.acl-long.1778/) (Fujitsu Limited / RIKEN AIP / Institute of Science Tokyo / Tokai University).
- **TurboQuant**: Amir Zandieh, Majid Daliri, Majid Hadian, and Vahab Mirrokni. 2025. *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874) (ICLR 2026; Google Research / NYU / Google DeepMind).
- **DFlash**: Jian Chen, Yesheng Liang, and Zhijian Liu. 2026. *DFlash: Block Diffusion for Flash Speculative Decoding*. [`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036) (UC San Diego).
- **DFlash-2**: Inco AI. 2026. *DFlash 2: Keep Drafting Parallel*. [inco.ai/blog/dflash2](https://inco.ai/blog/dflash2/).
- **Muse Glimmer 1.5**: Meta Superintelligence Labs. 2026. *Muse Glimmer 1.5 (30B NVFP4 & DFlash-2 Assistant)*. [HuggingFace](https://huggingface.co/collections/meta-models/muse-glimmer-15) ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), [Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md), Perception Encoder [`arXiv:2504.13181`](https://arxiv.org/abs/2504.13181)).

---

## English Summary

Single-GPU `sm_120a` CUDA inference engine for **Meta Muse Glimmer 1.5 30B NVFP4** on **Desktop RTX 5090 (32GB)** (Windows 10/11, CUDA 13.0+, VS2022 Build Tools, 32GB+ RAM recommended). Laptop RTX 5090 (24GB) is **not** supported at 1M context (`29.04 GiB` VRAM used).

- **Features**: 1,048,576 (1M) context via custom training-free `PHOTON-γ` KV compression, native vision input, tool calling, multi-turn KV prefix reuse, DFlash-2 Tree + Prompt Lookup speculative decoding, OpenAI-compatible API (`http://127.0.0.1:8000/v1`), full Unicode/spaces Windows path support.
- **Measured (Official Standard Meta NVFP4, `448.5 W` power cap, 1M ctx)**:
  - **Load**: `5.66 s` (`29.04 GiB` VRAM used / `2.78 GiB` free)
  - **Prefill**: `13,280 t/s` @ `26K` steady · `12,740 t/s` @ `88K` · `13,117 t/s` @ `131K` · `12,995 t/s` @ `262K` (`20.18 s`)
  - **Short-prompt prefill (2026-12-22)**: `16 ms` @ `111` · `43 ms` @ `511` · `237 ms` @ `3,199` tok (was `238` / `439` / `673 ms`); output is not bit-identical to the previous build
  - **vs. Basalt 0.10.0 / Meta `muse-inference` 0.1.0rc6 on the same PC** (greedy, single request): decode code `421 / 388 / 285 t/s`, EN `264 / 248 / 176`, JA `171 / 175 / 124`; JSON `809 / 912 / —` (Basalt is faster); prefill @ 100K `13,100 / 7,260 / — t/s`. This engine uses approximate KV compression
  - **Decode**: `212–214 t/s` (EN/JA prose) · `391 t/s` (code edit) · **`581 t/s`** (Python coding) · `379–511 t/s` (`26K–262K` NIAH)
  - **Fidelity**: `768/768` (100%) greedy token match vs BF16-attention reference on short EN/JA/Code; `5/5` (100%) NIAH recall up to `262K`.
- **Quickstart**: Run `setup.bat` → `start.bat`.
