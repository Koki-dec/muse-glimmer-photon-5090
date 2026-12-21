"""Build a JA+EN+Code+Special draft shortlist for Muse Glimmer 1.5 (vocab=202,048).

Note: A pre-built 131,072-token shortlist is already included at
`engine/draft_shortlist_jaen_131072.bin`. Use this script only if you want
to regenerate or customize the draft shortlist size/language mix.

Usage:
    python server/build_shortlist.py --tokenizer models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json --out engine/draft_shortlist_custom.bin --size 131072
"""
import argparse
import json
import struct
from pathlib import Path


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=131072)
    args = ap.parse_args()

    raw = json.loads(Path(args.tokenizer).read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    id_to_tok = [""] * 202048
    for s, tid in vocab.items():
        if 0 <= tid < 202048:
            id_to_tok[tid] = s
    for at in raw.get("added_tokens", []):
        tid = at.get("id")
        if isinstance(tid, int) and 0 <= tid < 202048:
            id_to_tok[tid] = at.get("content", "")

    c2b = bytes_to_unicode()

    def decode_tok(s):
        if not s:
            return ""
        try:
            return bytes(c2b[ch] for ch in s if ch in c2b).decode("utf-8", errors="ignore")
        except Exception:
            return s

    specials = list(range(200000, 202048))
    kana, cjk_short, ascii_freq, other_sym = [], [], [], []
    for tid in range(200000):
        d = decode_tok(id_to_tok[tid])
        if not d:
            continue
        if tid < 256:
            ascii_freq.append(tid)
            continue
        has_kana = any("\u3040" <= c <= "\u30ff" or "\u3000" <= c <= "\u303f" or "\uff00" <= c <= "\uffef" for c in d)
        has_cjk = any("\u4e00" <= c <= "\u9fff" for c in d)
        all_asc = all(ord(c) < 128 for c in d)
        has_other_script = any(
            ("\u0600" <= c <= "\u06ff") or ("\u0400" <= c <= "\u04ff") or ("\u0e00" <= c <= "\u0e7f")
            or ("\uac00" <= c <= "\ud7af") or ("\u0900" <= c <= "\u097f") or ("\u0590" <= c <= "\u05ff")
            for c in d
        )
        if has_other_script:
            continue
        if has_kana:
            kana.append(tid)
        elif has_cjk and len(d) <= 2:
            cjk_short.append(tid)
        elif all_asc:
            ascii_freq.append(tid)
        elif len(d) <= 3:
            other_sym.append(tid)

    chosen, seen = [], set()

    def add_list(lst, limit=None):
        cnt = 0
        for x in lst:
            if len(chosen) >= args.size:
                return
            if limit is not None and cnt >= limit:
                return
            if x not in seen:
                seen.add(x)
                chosen.append(x)
                cnt += 1

    add_list(specials)
    add_list(kana)
    add_list(cjk_short, 24000)
    add_list(ascii_freq, 90000)
    add_list(other_sym, 12000)
    add_list(cjk_short)
    add_list(ascii_freq)
    add_list(range(200000))
    chosen = sorted(chosen[:args.size])
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(struct.pack(f"<{len(chosen)}i", *chosen))
    print(f"Wrote {len(chosen)} tokens -> {out_p} ({out_p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
