import json
import sys
from collections import Counter

segs = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "out_fast/segments.jsonl")]
outdir = sys.argv[2] if len(sys.argv) > 2 else "out_fast"

lp = sorted(s["avg_logprob"] for s in segs)
n = len(lp)


def pct(p):
    return lp[min(n - 1, int(n * p))]


print(f"段数 {n}  总字符 {sum(len(s['text']) for s in segs)}")
print(f"avg_logprob 分位: p10={pct(.1):.2f} p25={pct(.25):.2f} 中位={pct(.5):.2f} p75={pct(.75):.2f}")
for th in (-1.0, -0.75, -0.5, -0.3):
    k = sum(1 for s in segs if s["avg_logprob"] < th)
    print(f"  低于 {th:>5}: {k:3d} 段 ({k / n:.1%})")

gaps = [segs[i + 1]["start"] - segs[i]["end"] for i in range(len(segs) - 1)]
big = sum(1 for g in gaps if g > 1.5)
print(f"段间静默 >1.5s 的空档：{big} 处")

blocks, cur, t0 = [], [], None
for s in segs:
    if t0 is None:
        t0 = s["start"]
    cur.append(s["text"].strip())
    if s["end"] - t0 >= 25:
        blocks.append((t0, s["end"], "".join(cur)))
        cur, t0 = [], None
if cur:
    blocks.append((t0, segs[-1]["end"], "".join(cur)))


def ts(x):
    return f"{int(x) // 60:02d}:{int(x) % 60:02d}"


with open(f"{outdir}/blocks.txt", "w") as fh:
    for a, b, t in blocks:
        fh.write(f"[{ts(a)}] {t}\n")
print(f"写成 {len(blocks)} 个 ~25s 段落块 -> {outdir}/blocks.txt")

low = sorted([s for s in segs if s["avg_logprob"] < -0.5], key=lambda s: s["avg_logprob"])
with open(f"{outdir}/review.md", "w") as fh:
    fh.write(f"# 复核清单（avg_logprob < -0.5，共 {len(low)} / {n} 段）\n\n")
    for s in low:
        fh.write(f"- **{ts(s['start'])}–{ts(s['end'])}**  `{s['avg_logprob']:.2f}`  {s['text'].strip()}\n")
print(f"复核清单 {len(low)} 段 -> {outdir}/review.md")
