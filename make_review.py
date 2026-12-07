"""成稿整理：把 segments.jsonl 整理成阅读稿 blocks.txt 与复核清单 review.md。

    python3 make_review.py out/segments.jsonl out [--low -0.5] [--block 25]
"""
import argparse
import json
import os


def load_segments(path):
    """读取 segments.jsonl，跳过残行，并去掉续跑造成的重叠段。"""
    segs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                segs.append(json.loads(line))
            except ValueError:
                continue
    segs.sort(key=lambda s: s["start"])
    out = []
    for s in segs:
        if out and s["start"] < out[-1]["end"] - 0.05:
            continue
        out.append(s)
    return out


def ts(x):
    return f"{int(x) // 60:02d}:{int(x) % 60:02d}"


def make_blocks(segs, span=25.0):
    blocks, cur, t0 = [], [], None
    for s in segs:
        if t0 is None:
            t0 = s["start"]
        cur.append(s["text"].strip())
        if s["end"] - t0 >= span:
            blocks.append((t0, s["end"], "".join(cur)))
            cur, t0 = [], None
    if cur:
        blocks.append((t0, segs[-1]["end"], "".join(cur)))
    return blocks


def needs_review(s, low):
    return bool(s.get("review")) or s["avg_logprob"] < low


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments", nargs="?", default="out/segments.jsonl")
    ap.add_argument("outdir", nargs="?", default=None, help="默认与 segments.jsonl 同目录")
    ap.add_argument("--low", type=float, default=-0.5, help="avg_logprob 低于此值进入复核清单")
    ap.add_argument("--block", type=float, default=25.0, help="阅读稿每块秒数")
    args = ap.parse_args()
    outdir = args.outdir or os.path.dirname(os.path.abspath(args.segments))
    os.makedirs(outdir, exist_ok=True)

    segs = load_segments(args.segments)
    n = len(segs)
    if not n:
        raise SystemExit(f"{args.segments} 里没有可用的段")

    lp = sorted(s["avg_logprob"] for s in segs)

    def pct(p):
        return lp[min(n - 1, int(n * p))]

    print(f"段数 {n}  总字符 {sum(len(s['text']) for s in segs)}")
    print(f"avg_logprob 分位: p10={pct(.1):.2f} p25={pct(.25):.2f} 中位={pct(.5):.2f} p75={pct(.75):.2f}")
    for th in (-1.0, -0.75, -0.5, -0.3):
        k = sum(1 for s in segs if s["avg_logprob"] < th)
        print(f"  低于 {th:>5}: {k:3d} 段 ({k / n:.1%})")

    gaps = [segs[i + 1]["start"] - segs[i]["end"] for i in range(n - 1)]
    print(f"段间静默 >1.5s 的空档：{sum(1 for g in gaps if g > 1.5)} 处")

    blocks = make_blocks(segs, args.block)
    blocks_path = os.path.join(outdir, "blocks.txt")
    with open(blocks_path, "w", encoding="utf-8") as fh:
        for a, _, t in blocks:
            fh.write(f"[{ts(a)}] {t}\n")
    print(f"写成 {len(blocks)} 个 ~{args.block:g}s 段落块 -> {blocks_path}")

    low = sorted((s for s in segs if needs_review(s, args.low)), key=lambda s: s["avg_logprob"])
    review_path = os.path.join(outdir, "review.md")
    with open(review_path, "w", encoding="utf-8") as fh:
        fh.write(f"# 复核清单（review 标记或 avg_logprob < {args.low}，共 {len(low)} / {n} 段）\n\n")
        for s in low:
            fh.write(f"- **{ts(s['start'])}–{ts(s['end'])}**  `{s['avg_logprob']:.2f}`  {s['text'].strip()}\n")
    print(f"复核清单 {len(low)} 段 -> {review_path}")


if __name__ == "__main__":
    main()
