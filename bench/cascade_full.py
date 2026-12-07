"""级联实验：快模型全量 + 只重解可疑窗口。结论：不采用（见 README 第三节第 4 条）。

    python3 cascade_full.py --fast out_fast/segments.jsonl \
        --slow medium_raw/segments.jsonl --audio 音频.wav \
        --ref 校订稿.txt --q 0.25 [--fast-wall 334 --slow-speed 2.28]
"""
import argparse
import difflib
import json
import time

import numpy as np
from opencc import OpenCC

from bench import lev, norm

cc = OpenCC("t2s")
W = 15.0


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def fold(s):
    return cc.convert(s)


def bucket(segs, t0, t1):
    return "".join(s["text"] for s in segs if s["end"] > t0 and s["start"] < t1)


def ref(path):
    return norm(fold(open(path, encoding="utf-8").read()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", required=True, help="快模型 segments.jsonl（将成为主体）")
    ap.add_argument("--slow", required=True, help="对照模型 segments.jsonl（用于算分歧）")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--ref", required=True, help="人工校订稿，纯文本")
    ap.add_argument("--q", type=float, default=0.25, help="重解最分歧的前百分之几")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fast-wall", type=float, default=None, help="快模型整集实测耗时（秒），用于估算成本")
    ap.add_argument("--slow-speed", type=float, default=None, help="慢模型整集实测倍速，用于估算成本")
    args = ap.parse_args()
    medium = load(args.slow)
    turbo = load(args.fast)
    R = ref(args.ref)
    if not R:
        raise SystemExit("参考稿为空")
    span_end = max(s["end"] for s in medium + turbo)

    def cer(segs_or_text):
        t = segs_or_text if isinstance(segs_or_text, str) else "".join(s["text"] for s in segs_or_text)
        h = norm(fold(t))
        return lev(h, R) / len(R), len(h)

    c_m, n_m = cer(medium)
    c_t, n_t = cer(turbo)
    print(f"[基线] medium b5 : CER {c_m:.2%}  {n_m} 字")
    print(f"[基线] turbo  b1 : CER {c_t:.2%}  {n_t} 字", flush=True)

    wins, t = [], 0.0
    while t < span_end:
        tm = norm(fold(bucket(medium, t, t + W)))
        tf = norm(fold(bucket(turbo, t, t + W)))
        if len(tm) > 4 and len(tf) > 4:
            wins.append((t, difflib.SequenceMatcher(None, tm, tf).ratio()))
        t += W
    wins.sort(key=lambda x: x[1])
    k = int(len(wins) * args.q)
    picked = sorted(w[0] for w in wins[:k])
    spans = []
    for s in picked:
        if spans and s - (spans[-1][0] + spans[-1][1]) < 20:
            spans[-1] = (spans[-1][0], s + W - spans[-1][0])
        else:
            spans.append((s, W))
    total = sum(length for _, length in spans)
    print(f"[分歧门控] 选中 {k}/{len(wins)} 窗口 → {len(spans)} 段，共 {total:.0f}s "
          f"({total / span_end:.0%} 音频)", flush=True)

    import av
    c = av.open(args.audio)
    st = c.streams.audio[0]
    res = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    for f in c.decode(st):
        for rf in res.resample(f):
            chunks.append(rf.to_ndarray().reshape(-1))
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0

    from faster_whisper import WhisperModel
    m = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=args.threads)
    t0 = time.time()
    fixed = []
    for start, length in spans:
        chunk = audio[int(start * 16000):int((start + length) * 16000)]
        segs, _ = m.transcribe(chunk, language="zh", beam_size=5,
                               vad_filter=True, condition_on_previous_text=False)
        fixed.append((start, start + length, [s.text for s in segs]))
    el = time.time() - t0
    print(f"[重解] {total:.0f}s 音频耗时 {el:.0f}s（{total / max(el, 1e-9):.2f}x）", flush=True)

    text, used = [], set()
    for s in turbo:
        mid = (s["start"] + s["end"]) / 2
        hit = None
        for idx, (lo, hi, _) in enumerate(fixed):
            if lo <= mid < hi:
                hit = idx
                break
        if hit is None:
            text.append(s["text"])
        elif hit not in used:
            used.add(hit)
            text.append("".join(fixed[hit][2]))
    joined = "".join(text)
    c_h, n_h = cer(joined)
    print(f"[合并] CER {c_h:.2%}  {n_h} 字  ← turbo {c_t:.2%} / medium {c_m:.2%}")
    if args.fast_wall and args.slow_speed:
        dur = len(audio) / 16000
        base = dur / args.slow_speed
        cost = args.fast_wall + el
        print(f"[成本] 快模型 {args.fast_wall:.0f}s + 重解 {el:.0f}s ≈ {cost:.0f}s；"
              f"纯慢模型 ≈ {base:.0f}s；相对提速 {base / cost:.2f}x")
    print(joined[:200])


if __name__ == "__main__":
    main()
