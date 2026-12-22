"""OpenAI-compatible streaming HTTP server wrapping muse-glimmer-engine (sm_120a / RTX 5090).

Features: text, multi-image vision, reasoning_effort, exact temp/top_p/top_k sampling,
function/tool calling (<atem:function_calls>), and multi-turn KV prefix reuse.
"""
import base64
import codecs
import html
import ipaddress
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import numpy as np
from PIL import Image
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent


def _detect_cuda_bin() -> str:
    env_bin = os.environ.get("MG_CUDA_BIN", "").strip()
    if env_bin and Path(env_bin).is_dir():
        return env_bin
    cuda_path = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path:
        for sub in ("bin/x64", "bin"):
            p = Path(cuda_path) / sub
            if list(p.glob("cublasLt64_1[3-9]*.dll")):
                return str(p)
    tk_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if tk_root.is_dir():
        for pat in ("v1[4-9]*", "v13*"):
            for ver in sorted(tk_root.glob(pat), reverse=True):
                for sub in ("bin/x64", "bin"):
                    p = ver / sub
                    if list(p.glob("cublasLt64_1[3-9]*.dll")):
                        return str(p)
    nvcc = shutil.which("nvcc")
    if nvcc:
        p = Path(nvcc).resolve().parent
        for cand in (p / "x64", p):
            if list(cand.glob("cublasLt64_1[3-9]*.dll")):
                return str(cand)
    return ""


HOST = os.environ.get("MG_HOST", "127.0.0.1")
PORT = int(os.environ.get("MG_PORT", "8000"))
ALLOW_REMOTE = os.environ.get("MG_ALLOW_REMOTE", "0") == "1"
ALLOW_LOCAL_IMAGE_PATH = os.environ.get("MG_ALLOW_LOCAL_IMAGE_PATH", "0") == "1"
ALLOW_PRIVATE_IMAGE_URL = os.environ.get("MG_ALLOW_PRIVATE_IMAGE_URL", "0") == "1"
CORS_ANY = os.environ.get("MG_CORS_ANY", "0") == "1"
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_IMAGE_BYTES = 32 * 1024 * 1024
CTX_LEN = int(os.environ.get("MG_CTX", "1048576"))
PHOTON_TOP_BLK = os.environ.get("MG_PHOTON_TOP_BLK", "16384")
PHOTON_MIN_BLK = os.environ.get("MG_PHOTON_MIN_BLK", "512")
PF_CHUNK = os.environ.get("MG_PF_CHUNK", "2688")
MODEL_ID = os.environ.get("MG_MODEL_ID", "glimmer_1_5")

MODEL_DIR = Path(os.environ.get("MG_MODEL_DIR", str(ROOT_DIR / "models" / "Muse-Glimmer-1.5-30B-NVFP4")))
ASST_DIR = Path(os.environ.get("MG_ASST_DIR", str(ROOT_DIR / "models" / "Muse-Glimmer-1.5-30B-NVFP4-assistant")))
ENGINE_EXE = Path(os.environ.get("MG_ENGINE_EXE", str(ROOT_DIR / "bin" / "muse-glimmer-engine.exe")))
SHORTLIST = Path(os.environ.get("MG_SHORTLIST", str(ROOT_DIR / "engine" / "draft_shortlist_jaen_131072.bin")))
USE_SPEC = os.environ.get("MG_SPEC", "auto")
VARIANT = "standard"
CUDA_BIN_DIR = _detect_cuda_bin()
LOG_PATH = Path(os.environ.get("MG_LOG_PATH", str(ROOT_DIR / "server.log")))
PID_PATH = Path(os.environ.get("MG_PID_PATH", str(ROOT_DIR / "server.pid")))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0


def _is_allowed_client(ip_str: str) -> bool:
    if ALLOW_REMOTE:
        return True
    try:
        ip = ipaddress.ip_address(ip_str)
        if ip.version == 6 and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return ip.is_loopback
    except Exception:
        return False


def _load_tokenizer_and_template():
    if not (MODEL_DIR / "tokenizer.json").exists():
        raise FileNotFoundError(f"tokenizer.json not found in {MODEL_DIR}. Run setup.bat first.")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    added = {
        int(t["id"]): t["content"]
        for t in json.loads((MODEL_DIR / "tokenizer.json").read_text(encoding="utf-8")).get("added_tokens", [])
    }
    raw_tmpl = (MODEL_DIR / "chat_template.jinja").read_text(encoding="utf-8")
    raw_tmpl = raw_tmpl.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    raw_tmpl = raw_tmpl.replace("{% generation %}", "").replace("{% endgeneration %}", "")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    return tok, added, env.from_string(raw_tmpl)


def _build_byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTE_DEC = _build_byte_decoder()
TOKENIZER = None
ADDED_TOKENS = {}
CHAT_TEMPLATE = None

EOS_TOK_ID = 200001
EOT_TOK_ID = 200008
STOP_IDS = {EOS_TOK_ID, EOT_TOK_ID}


class IncrementalByteLevelDecoder:
    """O(1)-per-token streaming decoder for ByteLevel BPE; buffers split UTF-8 bytes to eliminate U+FFFD."""

    def __init__(self, tokenizer, added_map, byte_dec):
        self.tok = tokenizer
        self.added = added_map
        self.byte_dec = byte_dec
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, tid: int) -> str:
        sp = self.added.get(tid)
        if sp is not None:
            return self.dec.decode(b"", final=True) + sp
        rt = self.tok.id_to_token(tid)
        if rt is None:
            return ""
        if all(ch in self.byte_dec for ch in rt):
            return self.dec.decode(bytes(self.byte_dec[ch] for ch in rt), final=False)
        return self.dec.decode(b"", final=True) + self.tok.decode([tid], skip_special_tokens=False)

    def finish(self) -> str:
        return self.dec.decode(b"", final=True)


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    if sys.stdout and not sys.stdout.closed:
        try:
            print(line, flush=True)
        except Exception:
            pass
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def smart_resize(h: int, w: int, patch_mul: int, max_tokens: int):
    ih, iw = h / patch_mul, w / patch_mul
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = (max_tokens / ratio) ** 0.5
        iw = ih * ratio
    cands = set(itertools.product([math.floor(ih), math.ceil(ih)], [math.floor(iw), math.ceil(iw)]))
    cands = [(a, b) for a, b in cands if a >= 1 and b >= 1 and a * b <= max_tokens]
    if not cands:
        cands = [(max(1, round(ih)), max(1, round(iw)))]
    ph, pw = min(cands, key=lambda g: abs(g[0] / g[1] - h / w))
    return ph * patch_mul, pw * patch_mul


def preprocess_image_bytes(raw: bytes, tmp_dir: Path, idx: int):
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    patch_size, merge_size, temporal, max_tokens = 14, 2, 2, 4096
    rh, rw = smart_resize(img.height, img.width, patch_size * merge_size, max_tokens)
    img = img.resize((rw, rh), Image.Resampling.LANCZOS)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
    arr = arr.transpose(2, 0, 1)
    gh, gw = rh // patch_size, rw // patch_size
    patches = arr.reshape(3, gh, patch_size, gw, patch_size).transpose(1, 3, 0, 2, 4)
    patches = np.repeat(patches[:, :, None, :, :, :], temporal, axis=2)
    flat = patches.reshape(gh * gw, temporal * 3 * patch_size * patch_size).astype(np.float32)
    out_p = tmp_dir / f"img_{idx}.bin"
    flat.tofile(str(out_p))
    return str(out_p), gh, gw, (gh * gw) // 4


def _validate_remote_image_url(url: str):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Unsupported image URL scheme")
    if ALLOW_PRIVATE_IMAGE_URL:
        return
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except Exception as exc:
        raise ValueError(f"Failed to resolve image host: {exc}")
    for _, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if ip.version == 6 and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError("Private/loopback image URLs are blocked by default (set MG_ALLOW_PRIVATE_IMAGE_URL=1 to allow)")


class _SafeImageRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_remote_image_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_IMAGE_OPENER = urllib.request.build_opener(_SafeImageRedirectHandler())


def fetch_image_bytes(url: str) -> bytes:
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        if len(b64) > (MAX_IMAGE_BYTES * 4 // 3) + 64:
            raise ValueError(f"Base64 image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
        raw = base64.b64decode(b64)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
        return raw
    if url.startswith("http://") or url.startswith("https://"):
        _validate_remote_image_url(url)
        req = urllib.request.Request(url, headers={"User-Agent": "muse-glimmer-photon/1.0"})
        with _IMAGE_OPENER.open(req, timeout=15) as resp:
            raw = resp.read(MAX_IMAGE_BYTES + 1)
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError(f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
            return raw
    if ALLOW_LOCAL_IMAGE_PATH:
        p = Path(url)
        if p.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError(f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
        return p.read_bytes()
    raise ValueError("Image URL must be data: URI or http(s):// URL (set MG_ALLOW_LOCAL_IMAGE_PATH=1 to allow local file paths)")


def _normalize_tool_args(args):
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            v = json.loads(args)
            return v if isinstance(v, dict) else {"value": v}
        except Exception:
            return {"raw": args}
    return {}


def _build_tool_param_types(tools):
    out = {}
    for t in (tools or []):
        if t.get("type") == "namespace":
            ns = t.get("name", "")
            for m in (t.get("tools") or []):
                fn = m.get("function") or m
                nm = f"{ns}.{fn.get('name', '')}"
                props = (fn.get("parameters") or {}).get("properties") or {}
                out[nm] = {k: (v.get("type") if isinstance(v, dict) else None) for k, v in props.items()}
        else:
            fn = t.get("function") or t
            nm = fn.get("name", "")
            props = (fn.get("parameters") or {}).get("properties") or {}
            out[nm] = {k: (v.get("type") if isinstance(v, dict) else None) for k, v in props.items()}
    return out


def _coerce_param(val: str, schema_type):
    if schema_type == "string":
        return val
    s = val.strip()
    if schema_type in ("boolean", "integer", "number", "array", "object", "null"):
        try:
            return json.loads(s)
        except Exception:
            return val
    if s in ("true", "false", "null"):
        return json.loads(s)
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            pass
    return val


_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', re.DOTALL)
_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', re.DOTALL)


def _parse_atem_calls(block: str, param_types: dict):
    calls = []
    for im in _INVOKE_RE.finditer(block):
        fname = html.unescape(im.group(1)).strip()
        body = im.group(2)
        ptypes = param_types.get(fname, {})
        args = {}
        for pm in _PARAM_RE.finditer(body):
            pname = html.unescape(pm.group(1))
            pval = pm.group(2)
            args[pname] = _coerce_param(pval, ptypes.get(pname))
        calls.append((fname, args))
    return calls


def build_prompt_ids(messages, reasoning_effort: str, tmp_dir: Path, tools=None):
    img_specs = []
    vis_counts = []
    norm_msgs = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        nm = {"role": role}
        if role == "tool":
            if m.get("name"):
                nm["name"] = m["name"]
            if m.get("tool_call_id"):
                nm["tool_call_id"] = m["tool_call_id"]
        if role == "assistant":
            rc = m.get("reasoning_content") or m.get("reasoning")
            if rc:
                nm["reasoning_content"] = str(rc)
            if m.get("tool_calls"):
                ntcs = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    ntcs.append({
                        "id": tc.get("id", ""),
                        "type": tc.get("type", "function"),
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": _normalize_tool_args(fn.get("arguments")),
                        },
                    })
                nm["tool_calls"] = ntcs
        if isinstance(content, list):
            parts = []
            for p in content:
                pt = p.get("type", "")
                if pt in ("image_url", "image", "input_image"):
                    u = p.get("image_url")
                    if isinstance(u, dict):
                        u = u.get("url", "")
                    if not u:
                        u = p.get("url") or p.get("image") or ""
                    raw = fetch_image_bytes(u)
                    path, gh, gw, ntok = preprocess_image_bytes(raw, tmp_dir, len(img_specs))
                    img_specs.append((path, gh, gw))
                    vis_counts.append(ntok)
                    parts.append({"type": "image"})
                elif pt in ("text", "input_text", "output_text"):
                    parts.append({"type": "text", "text": p.get("text", "")})
            nm["content"] = parts
        elif content is None:
            nm["content"] = ""
        else:
            nm["content"] = str(content)
        norm_msgs.append(nm)

    effort = reasoning_effort if reasoning_effort in ("low", "medium", "high", "xhigh") else "low"
    rendered = CHAT_TEMPLATE.render(
        messages=norm_msgs,
        tools=tools if tools else None,
        add_generation_prompt=True,
        reasoning_effort=effort,
        current_date=time.strftime("%Y-%m-%d"),
    )
    for ntok in vis_counts:
        rendered = rendered.replace("<|patch|>", "<|patch|>" * ntok, 1)
    ids = TOKENIZER.encode(rendered, add_special_tokens=True).ids
    if len(ids) >= 2 and ids[0] == 200000 and ids[1] == 200000:
        ids = ids[1:]
    return ids, img_specs


class EngineDaemon:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.ready = False
        self.ctx_len = CTX_LEN
        self.last_stats = {}

    def start(self):
        if not ENGINE_EXE.exists():
            raise FileNotFoundError(f"Engine binary not found: {ENGINE_EXE}. Run setup.bat or build.bat first.")
        if not MODEL_DIR.is_dir():
            raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}. Run setup.bat or download_models.py first.")
        if USE_SPEC != "none" and not ASST_DIR.is_dir():
            raise FileNotFoundError(f"Assistant model directory not found: {ASST_DIR}. Run setup.bat or download_models.py first.")
        env = os.environ.copy()
        if CUDA_BIN_DIR:
            env["MG_CUDA_BIN"] = CUDA_BIN_DIR
            env["PATH"] = CUDA_BIN_DIR + os.pathsep + env.get("PATH", "")
        else:
            log("[WARN] CUDA 13+ bin directory (cublasLt64_13.dll) was not auto-detected. Set MG_CUDA_BIN if startup fails.")
        cmd = [
            str(ENGINE_EXE),
            "--target", str(MODEL_DIR),
            "--asst", str(ASST_DIR),
            "--shortlist", str(SHORTLIST),
            "--spec", str(USE_SPEC),
            "--df-mode", "3",
            "--tree-m", "48",
            "--tree-temp", "1.43",
            "--tree-beta", "1.00",
            "--tree-sel-alpha", "1.00",
            "--tree-keep-spine", "0",
            "--photon-top-blocks", str(PHOTON_TOP_BLK),
            "--photon-min-blocks", str(PHOTON_MIN_BLK),
            "--pf-chunk", str(PF_CHUNK),
            "--ctx", str(self.ctx_len),
            "--stdio",
        ]
        log(f"Starting native engine: {' '.join(cmd)}")
        kwargs = {"creationflags": NO_WINDOW} if NO_WINDOW else {}
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            **kwargs,
        )
        for line in self.proc.stdout:
            line = line.strip()
            log(f"[eng] {line}")
            if line.startswith("READY "):
                self.ready = True
                log("Native engine READY")
                return
        rc = self.proc.wait()
        if rc in (-1073741515, 3221225781):
            raise RuntimeError(
                "Engine exited with 0xC0000135 (missing DLL, usually cublasLt64_13.dll / cudart64_13.dll). "
                "Install CUDA Toolkit 13.0+ or set MG_CUDA_BIN to its bin\\x64 folder."
            )
        raise RuntimeError(f"Native engine exited before READY (exit code {rc}). Check server.log and free VRAM.")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.ready = False

    def stream_gen(self, prompt_ids, img_specs, max_new, temp, top_p, top_k):
        with self.lock:
            if not self.proc or self.proc.poll() is not None:
                raise RuntimeError("Engine process not running")
            parts = [
                "GEN",
                str(max(1, int(max_new))),
                f"{float(temp):.4f}",
                f"{float(top_p):.4f}",
                str(int(top_k)),
                str(len(img_specs)),
            ]
            for path, gh, gw in img_specs:
                enc_path = urllib.parse.quote(path, safe=":/\\._-")
                parts.extend([enc_path, str(gh), str(gw)])
            parts.append(",".join(map(str, prompt_ids)))
            self.proc.stdin.write(" ".join(parts) + "\n")
            self.proc.stdin.flush()
            got_done = False
            try:
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        raise RuntimeError("Engine EOF")
                    line = line.strip()
                    if line.startswith("TOK "):
                        yield ("tok", int(line[4:]))
                    elif line.startswith("DONE "):
                        self.last_stats = line
                        log(line)
                        got_done = True
                        yield ("done", line)
                        return
                    elif line.startswith("ERR "):
                        got_done = True
                        raise RuntimeError(line)
            finally:
                if not got_done and self.proc and self.proc.poll() is None:
                    while True:
                        ln = self.proc.stdout.readline()
                        if not ln or ln.startswith("DONE ") or ln.startswith("ERR "):
                            break


ENGINE = EngineDaemon()


class ChannelSplitter:
    """Splits Muse Glimmer 1.5 output stream: self (reasoning), user/commentary (content), and <atem:function_calls> (tool_call)."""

    def __init__(self, param_types=None):
        self.buf = ""
        self.channel = "init"
        self.param_types = param_types or {}

    def _emit_tool_buf(self, block: str):
        calls = _parse_atem_calls(block, self.param_types)
        if calls:
            return [("tool_call", c) for c in calls]
        if block.strip():
            return [("content", block)]
        return []

    def feed(self, text: str):
        self.buf += text
        out = []
        while self.buf:
            if self.channel == "init":
                idx = self.buf.find("<|message|>")
                if idx == -1:
                    if len(self.buf) > 80:
                        self.channel = "content"
                        out.append(("content", self.buf))
                        self.buf = ""
                    break
                hdr = self.buf[:idx]
                self.buf = self.buf[idx + len("<|message|>"):]
                if "to=self" in hdr:
                    self.channel = "reasoning"
                elif ("to=user" in hdr) or ("to=commentary" in hdr) or ("to=" not in hdr):
                    self.channel = "content"
                else:
                    self.channel = "tool_buf"
                continue
            elif self.channel == "tool_buf":
                m_end = self.buf.find("</atem:function_calls>")
                m_eom = self.buf.find("<|eom|>")
                m_st = self.buf.find("<|start|>")
                if m_end != -1:
                    end_pos = m_end + len("</atem:function_calls>")
                    out.extend(self._emit_tool_buf(self.buf[:end_pos]))
                    self.buf = self.buf[end_pos:]
                    self.channel = "init"
                    continue
                cut = -1
                if m_eom != -1 and m_st != -1:
                    cut = min(m_eom, m_st)
                elif m_eom != -1:
                    cut = m_eom
                elif m_st != -1:
                    cut = m_st
                if cut != -1:
                    out.extend(self._emit_tool_buf(self.buf[:cut]))
                    self.buf = self.buf[cut + len("<|eom|>"):] if m_eom == cut else self.buf[cut:]
                    self.channel = "init"
                    continue
                break
            elif self.channel == "reasoning":
                m_eom = self.buf.find("<|eom|>")
                m_st = self.buf.find("<|start|>")
                cut = min(x for x in (m_eom, m_st) if x != -1) if (m_eom != -1 or m_st != -1) else -1
                if cut != -1:
                    if cut > 0:
                        out.append(("reasoning", self.buf[:cut]))
                    self.buf = self.buf[cut + len("<|eom|>"):] if m_eom == cut else self.buf[cut:]
                    self.channel = "init"
                    continue
                safe = len(self.buf) - 10
                if safe > 0:
                    out.append(("reasoning", self.buf[:safe]))
                    self.buf = self.buf[safe:]
                break
            else:
                m_tc = self.buf.find("<atem:function_calls>")
                m_st = self.buf.find("<|start|>")
                m_eom = self.buf.find("<|eom|>")
                cands = [x for x in (m_tc, m_st, m_eom) if x != -1]
                cut = min(cands) if cands else -1
                if cut != -1:
                    if cut > 0:
                        out.append(("content", self.buf[:cut]))
                    if m_tc == cut:
                        self.buf = self.buf[cut:]
                        self.channel = "tool_buf"
                    elif m_eom == cut:
                        self.buf = self.buf[cut + len("<|eom|>"):]
                        self.channel = "init"
                    else:
                        self.buf = self.buf[cut:]
                        self.channel = "init"
                    continue
                safe = len(self.buf) - 24
                if safe > 0:
                    out.append(("content", self.buf[:safe]))
                    self.buf = self.buf[safe:]
                break
        return out

    def flush(self):
        out = []
        if self.buf:
            if self.channel == "tool_buf":
                out.extend(self._emit_tool_buf(self.buf))
            else:
                ch = "reasoning" if self.channel == "reasoning" else "content"
                out.append((ch, self.buf))
            self.buf = ""
        return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _allowed_cors_origin(self):
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return None
        if CORS_ANY:
            return "*"
        try:
            u = urllib.parse.urlparse(origin)
            if u.scheme in ("http", "https") and u.hostname in ("localhost", "127.0.0.1", "::1"):
                return origin
        except Exception:
            pass
        return None

    def _send_cors_headers(self):
        ao = self._allowed_cors_origin()
        if ao:
            self.send_header("Access-Control-Allow-Origin", ao)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        if not _is_allowed_client(self.client_address[0]):
            self._send_json(403, {"error": {"message": "Forbidden: localhost only (set MG_ALLOW_REMOTE=1 to override)"}})
            return
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self):
        if not _is_allowed_client(self.client_address[0]):
            self._send_json(403, {"error": {"message": "Forbidden: localhost only (set MG_ALLOW_REMOTE=1 to override)"}})
            return
        path = self.path.split("?", 1)[0]
        if path in ("/", "/v1"):
            self._send_json(200, {
                "ok": ENGINE.ready,
                "service": "Muse Glimmer 1.5 PHOTON-gamma (RTX 5090 sm_120a)",
                "model": MODEL_ID,
                "context_length": ENGINE.ctx_len,
                "endpoints": ["/health", "/v1/models", "/v1/chat/completions"],
            })
            return
        if path in ("/health", "/v1/health"):
            self._send_json(200, {
                "ok": ENGINE.ready,
                "backend": "native-sm120a",
                "variant": VARIANT,
                "model": MODEL_ID,
                "context_length": ENGINE.ctx_len,
                "pf_chunk": int(PF_CHUNK),
                "last_stats": ENGINE.last_stats,
            })
            return
        if path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "owned_by": "local-native-sm120a",
                    "context_length": ENGINE.ctx_len,
                    "modalities": ["text", "image"],
                }],
            })
            return
        self._send_json(404, {"error": {"message": "Not Found"}})

    def do_POST(self):
        if not _is_allowed_client(self.client_address[0]):
            self._send_json(403, {"error": {"message": "Forbidden: localhost only (set MG_ALLOW_REMOTE=1 to override)"}})
            return
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "Not Found"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length < 0:
                self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
                return
            if length > MAX_BODY_BYTES:
                self._send_json(413, {"error": {"message": f"Request body exceeds {MAX_BODY_BYTES // (1024 * 1024)} MiB limit"}})
                return
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("JSON body must be an object")
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
            return
        if not ENGINE.ready:
            self._send_json(503, {"error": {"message": "Engine not ready"}})
            return

        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(400, {"error": {"message": "'messages' must be a non-empty list"}})
            return
        tools = req.get("tools") or None
        param_types = _build_tool_param_types(tools)
        stream = bool(req.get("stream", False))
        try:
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 8192)
            temp = float(req.get("temperature", 0.0) if req.get("temperature") is not None else 0.0)
            top_p = float(req.get("top_p", 0.95) if req.get("top_p") is not None else 0.95)
            top_k = int(req.get("top_k", 64) if req.get("top_k") is not None else 64)
            if not (math.isfinite(temp) and math.isfinite(top_p)):
                raise ValueError("temperature and top_p must be finite numbers")
            temp = max(0.0, min(10.0, temp))
            top_p = max(0.0, min(1.0, top_p))
            top_k = max(0, min(1024, top_k))
            if max_tokens < 1:
                raise ValueError("max_tokens must be >= 1")
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid sampling parameter: {exc}"}})
            return
        effort = req.get("reasoning_effort") or (req.get("chat_template_kwargs") or {}).get("reasoning_effort") or "low"
        req_id = f"chatcmpl-{int(time.time() * 1000)}"
        created = int(time.time())

        with tempfile.TemporaryDirectory(prefix="mg_vis_") as td:
            try:
                prompt_ids, img_specs = build_prompt_ids(messages, effort, Path(td), tools=tools)
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Prompt/image prep error: {exc}"}})
                return

            if len(prompt_ids) >= ENGINE.ctx_len - 16:
                self._send_json(400, {"error": {"message": f"Prompt too long ({len(prompt_ids)} >= {ENGINE.ctx_len})"}})
                return
            max_tokens = max(1, min(max_tokens, ENGINE.ctx_len - len(prompt_ids) - 4))

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self._send_cors_headers()
                self.end_headers()

                def send_sse(obj):
                    data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(data)
                    self.wfile.flush()

                splitter = ChannelSplitter(param_types)
                inc_dec = IncrementalByteLevelDecoder(TOKENIZER, ADDED_TOKENS, BYTE_DEC)
                all_ids = []
                done_line = ""
                stopped = False
                tc_count = 0

                def emit_piece(ch, piece):
                    nonlocal tc_count
                    if ch == "tool_call":
                        fn_name, fn_args = piece
                        tc_id = f"call_{int(time.time() * 1000)}_{tc_count}"
                        send_sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                                  "choices": [{"index": 0, "delta": {"tool_calls": [{
                                      "index": tc_count, "id": tc_id, "type": "function",
                                      "function": {"name": fn_name, "arguments": json.dumps(fn_args, ensure_ascii=False)},
                                  }]}, "finish_reason": None}]})
                        tc_count += 1
                    else:
                        delta = {"reasoning_content": piece} if ch == "reasoning" else {"content": piece}
                        send_sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                                  "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

                try:
                    for kind, val in ENGINE.stream_gen(prompt_ids, img_specs, max_tokens, temp, top_p, top_k):
                        if kind == "done":
                            done_line = val
                            break
                        if stopped or val in STOP_IDS:
                            stopped = True
                            continue
                        all_ids.append(val)
                        delta_raw = inc_dec.push(val)
                        if not delta_raw:
                            continue
                        for ch, piece in splitter.feed(delta_raw):
                            emit_piece(ch, piece)
                    tail_raw = inc_dec.finish()
                    if tail_raw:
                        for ch, piece in splitter.feed(tail_raw):
                            emit_piece(ch, piece)
                    for ch, piece in splitter.flush():
                        emit_piece(ch, piece)
                    fin = "tool_calls" if tc_count > 0 else ("length" if (not stopped and len(all_ids) >= max_tokens) else "stop")
                    send_sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                              "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
                              "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(all_ids),
                                        "total_tokens": len(prompt_ids) + len(all_ids)},
                              "timings_raw": done_line})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception as exc:
                    log(f"Stream error: {exc}")
                return

            all_ids = []
            done_line = ""
            stopped = False
            try:
                for kind, val in ENGINE.stream_gen(prompt_ids, img_specs, max_tokens, temp, top_p, top_k):
                    if kind == "done":
                        done_line = val
                        break
                    if stopped or val in STOP_IDS:
                        stopped = True
                        continue
                    all_ids.append(val)
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc)}})
                return
            full_text = TOKENIZER.decode(all_ids, skip_special_tokens=False)
            splitter = ChannelSplitter(param_types)
            r_parts, c_parts, tcs = [], [], []
            for ch, piece in splitter.feed(full_text) + splitter.flush():
                if ch == "reasoning":
                    r_parts.append(piece)
                elif ch == "tool_call":
                    fn_name, fn_args = piece
                    tcs.append({
                        "id": f"call_{int(time.time() * 1000)}_{len(tcs)}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": json.dumps(fn_args, ensure_ascii=False)},
                    })
                else:
                    c_parts.append(piece)
            msg = {
                "role": "assistant",
                "reasoning_content": "".join(r_parts).strip(),
                "content": "".join(c_parts).strip(),
            }
            if tcs:
                msg["tool_calls"] = tcs
            self._send_json(200, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if tcs else ("length" if (not stopped and len(all_ids) >= max_tokens) else "stop"),
                }],
                "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(all_ids),
                          "total_tokens": len(prompt_ids) + len(all_ids)},
                "timings_raw": done_line,
            })


def main():
    global TOKENIZER, ADDED_TOKENS, CHAT_TEMPLATE
    TOKENIZER, ADDED_TOKENS, CHAT_TEMPLATE = _load_tokenizer_and_template()
    try:
        PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
    except Exception:
        pass
    try:
        LOG_PATH.write_text("", encoding="utf-8")
    except Exception:
        pass
    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as exc:
        log(f"Port {PORT} already bound: {exc}")
        sys.exit(1)
    server.daemon_threads = True
    try:
        ENGINE.start()
        log(f"READY! OpenAI API listening on http://{HOST}:{PORT}/v1 (model={MODEL_ID}, ctx={ENGINE.ctx_len}, pf_chunk={PF_CHUNK})")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        log(f"Fatal: {exc}")
        sys.exit(1)
    finally:
        ENGINE.stop()
        server.server_close()
        try:
            PID_PATH.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
