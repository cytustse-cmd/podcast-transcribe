"""faster-whisper 转录流水线：解码 / 逐段落盘 / 可续跑 / 专名订正 / 复核清单。

用法：
  python3 transcribe_fast.py 音频.m4a --outdir out [--model large-v3-turbo]
                                 [--beam 1] [--threads 4] [--terms terms.json]
                                 [--start 0] [--end 0]
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np

SR = 16000


def decode(path, start=0.0, end=0.0):
    import av
    c = av.open(path)
    s = c.streams.audio[0]
    res = av.AudioResampler(format="s16", layout="mono", rate=SR)
    chunks, t = [], 0.0
    for f in c.decode(s):
        for rf in res.resample(f):
            a = rf.to_ndarray().reshape(-1)
            t0, t1 = t, t + len(a) / SR
            t = t1
            if t1 <= start or (end and t0 >= end):
                continue
            if t0 < start:
                a = a[int((start - t0) * SR):]
            if end and t1 > end:
                a = a[: int((end - t0) * SR)]
            chunks.append(a)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def load_terms(path):
    if not path or not os.path.exists(path):
        return {}, []
    d = json.load(open(path))
    return d.get("variants", {}), d.get("hotwords", [])


def build_prompt(hotwords, tail=""):
    return tail


def autocorrect(text, variants):
    hits = Counter()
    for bad, good in sorted(variants.items(), key=lambda kv: -len(kv[0])):
        if bad == good or bad not in text:
            continue
        if good.startswith(bad) and len(good) > len(bad):
            pat = re.compile(re.escape(bad) + "(?!" + re.escape(good[len(bad)]) + ")")
        else:
            pat = re.compile(re.escape(bad))
        text, n = pat.subn(good, text)
        if n:
            hits[f"{bad}→{good}"] += n
    return text, hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--terms", default=os.path.join(os.path.dirname(__file__), "terms.json"))
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--low", type=float, default=-0.75, help="avg_logprob 低于此值进入复核清单")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    seg_path = os.path.join(args.outdir, "segments.jsonl")
    done_path = os.path.join(args.outdir, "progress.json")
    start = args.start
    if os.path.exists(done_path):
        prev = json.load(open(done_path))
        start = max(start, prev.get("next_start", 0.0))
        print(f"[resume] 从 {start:.1f}s 继续", flush=True)

    t_dec = time.time()
    audio = decode(args.audio, start, args.end)
    dur = len(audio) / SR
    print(f"[decode] {dur:.1f}s 音频，耗时 {time.time() - t_dec:.1f}s", flush=True)

    cc = None
    try:
        from opencc import OpenCC
        cc = OpenCC("t2s")
    except Exception:
        print("[warn] 未安装 opencc，跳过简繁统一", flush=True)

    from faster_whisper import WhisperModel
    t_load = time.time()
    model = WhisperModel(args.model, device="cpu", compute_type="int8",
                         cpu_threads=args.threads)
    print(f"[load] {args.model} int8 threads={args.threads}，{time.time() - t_load:.1f}s", flush=True)

    variants, hotwords = load_terms(args.terms)
    out = open(seg_path, "a" if start > 0 else "w")
    t0 = time.time()
    tail = ""
    n = 0
    flagged = 0
    corrections = Counter()
    segments, info = model.transcribe(
        audio, language="zh", beam_size=args.beam,
        hotwords=" ".join(hotwords) if hotwords else None,
        initial_prompt="以下是普通话简体中文的转写。",
        vad_filter=True, condition_on_previous_text=False,
        no_speech_threshold=0.5, word_timestamps=False,
    )
    for seg in segments:
        raw = seg.text.strip()
        if cc is not None:
            raw = cc.convert(raw)
        text, hits = autocorrect(raw, variants)
        corrections.update(hits)
        rec = {
            "start": round(start + seg.start, 2),
            "end": round(start + seg.end, 2),
            "text": text,
            "avg_logprob": round(seg.avg_logprob, 3),
            "no_speech": round(seg.no_speech_prob, 3),
        }
        risky = bool(re.search(r"[0-9A-Za-z]", text)) or rec["avg_logprob"] < args.low
        if risky:
            flagged += 1
            rec["review"] = True
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        n += 1
        if n % 20 == 0:
            json.dump({"done_until": round(start + seg.end, 2)},
                      open(done_path, "w"))
        if n % 50 == 0:
            el = time.time() - t0
            print(f"  {n} 段 / 走到 {start + seg.end:.0f}s / {el:.0f}s / "
                  f"{seg.end / max(el, 1e-9):.2f}x", flush=True)
    out.close()
    wall = time.time() - t0
    total = dur
    print(f"[done] {n} 段，{total:.0f}s 音频用 {wall:.0f}s（{total / wall:.2f}x 实时），"
          f"复核 {flagged} 段，自动订正 {sum(corrections.values())} 处", flush=True)


if __name__ == "__main__":
    main()
