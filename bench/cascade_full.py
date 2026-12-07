"""级联实验：快模型全量 + 只重解可疑窗口。结论：不采用（见 README 第三节第 4 条）。

    python3 cascade_full.py --fast out_fast/segments.jsonl \
        --slow medium_raw/segments.jsonl --audio 音频.wav \
        --ref 校订稿.txt --q 0.25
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
    return [json.loads(l) for l in open(path)]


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
    a = ap.parse_args()
    medium = load(a.slow)
    turbo = load(a.fast)
    R = ref(a.ref)

    def cer(segs_or_text):
        t = segs_or_text if isinstance(segs_or_text, str) else "".join(s["text"] for s in segs_or_text)
        h = norm(fold(t))
        return lev(h, R) / len(R), len(h)

    c_m, n_m = cer(medium)
    c_t, n_t = cer(turbo)
    print(f"[基线] medium b5 : CER {c_m:.2%}  {n_m} 字")
    print(f"[基线] turbo  b1 : CER {c_t:.2%}  {n_t} 字", flush=True)

    import difflib
    wins, t = [], 0.0
    while t < 2100:
        a = norm(fold(bucket(medium, t, t + W)))
        b = norm(fold(bucket(turbo, t, t + W)))
        if len(a) > 4 and len(b) > 4:
            wins.append((t, difflib.SequenceMatcher(None, a, b).ratio()))
        t += W
    wins.sort(key=lambda x: x[1])
    k = int(len(wins) * a.q)
    picked = sorted(w[0] for w in wins[:k])
    spans = []
    for s in picked:
        if spans and s - (spans[-1][0] + spans[-1][1]) < 20:
            spans[-1] = (spans[-1][0], s + W - spans[-1][0])
        else:
            spans.append((s, W))
    total = sum(l for _, l in spans)
    print(f"[分歧门控] 选中 {k}/{len(wins)} 窗口 → {len(spans)} 段，共 {total:.0f}s "
          f"({total / 2097:.0%} 音频)", flush=True)

    import av
    c = av.open(a.audio)
    st = c.streams.audio[0]
    res = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    for f in c.decode(st):
        for rf in res.resample(f):
            chunks.append(rf.to_ndarray().reshape(-1))
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0

    from faster_whisper import WhisperModel
    m = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=a.threads)
    t0 = time.time()
    fixed = []
    for start, length in spans:
        chunk = audio[int(start * 16000):int((start + length) * 16000)]
        segs, _ = m.transcribe(chunk, language="zh", beam_size=5,
                               vad_filter=True, condition_on_previous_text=False)
        fixed.append((start, start + length, [s.text for s in segs]))
    el = time.time() - t0
    print(f"[重解] {total:.0f}s 音频耗时 {el:.0f}s（{total / el:.2f}x）", flush=True)

    text, used = [], set()
    for s in turbo:
        mid = (s["start"] + s["end"]) / 2
        hit = None
        for idx, (a, b, t) in enumerate(fixed):
            if a <= mid < b:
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
    base = 2097 / 2.28
    print(f"[成本] turbo 334s + 重解 {el:.0f}s ≈ {334 + el:.0f}s；纯 medium ≈ {base:.0f}s；"
          f"相对提速 {base / (334 + el):.2f}x")
    print(joined[:200])


if __name__ == "__main__":
    main()
