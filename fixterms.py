"""专名订正验证：拿一段真实 ASR 输出跑 terms.json 词典，统计命中。用于校准词典。

    python3 fixterms.py out/segments.jsonl [terms.json]

不加载模型、不依赖 faster-whisper，订正逻辑与 transcribe_fast.py 完全一致。
"""
import json
import os
import sys

from transcribe_fast import autocorrect, load_terms

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    seg_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out", "segments.jsonl")
    terms_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "terms.json")
    variants, _ = load_terms(terms_path)
    if not variants:
        raise SystemExit(f"{terms_path} 里没有 variants")
    with open(seg_path, encoding="utf-8") as fh:
        segs = [json.loads(line) for line in fh if line.strip()]
    raw = "".join(s["text"] for s in segs)
    fixed, hits = autocorrect(raw, variants)
    print("raw chars", len(raw))
    print("distinct corrections", len(hits), "total substitutions", sum(hits.values()))
    for k, v in hits.most_common():
        print(f"  {k} x{v}")
    print("\n正写出现次数（订正前 → 订正后）：")
    for good in sorted(set(variants.values())):
        a, b = raw.count(good), fixed.count(good)
        if a or b:
            print(f"  {good}: {a} → {b}")
    leftover = {bad: fixed.count(bad) for bad in variants if bad not in variants.values() and fixed.count(bad)}
    if leftover:
        print("\n[warn] 订正后仍残留的错写（多半被前缀保护拦下，请人工确认）：", leftover)


if __name__ == "__main__":
    main()
