"""faster-whisper 转录流水线：解码 / 逐段落盘 / 可续跑 / 专名订正 / 复核清单。

用法：
  python3 transcribe_fast.py 音频.m4a --outdir out [--model large-v3-turbo]
                                 [--beam 1] [--threads 4] [--terms terms.json]
                                 [--start 0] [--end 0] [--window 600]
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from functools import lru_cache

import numpy as np

SR = 16000


def iter_pcm(path, start=0.0, end=0.0):
    """流式解码成 16 kHz 单声道 float32 块，只产出 [start, end) 区间。"""
    import av
    with av.open(path) as c:
        res = av.AudioResampler(format="s16", layout="mono", rate=SR)
        t = 0.0
        for f in c.decode(c.streams.audio[0]):
            for rf in res.resample(f):
                a = rf.to_ndarray().reshape(-1)
                t0, t1 = t, t + len(a) / SR
                t = t1
                if t1 <= start:
                    continue
                if end and t0 >= end:
                    return
                if t0 < start:
                    a = a[int((start - t0) * SR):]
                if end and t1 > end:
                    a = a[: int((end - t0) * SR)]
                yield a.astype(np.float32) / 32768.0


def decode(path, start=0.0, end=0.0):
    chunks = list(iter_pcm(path, start, end))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


class AudioWindows:
    """按窗口取音频，内存只保留一个窗口，不随节目时长增长。"""

    def __init__(self, chunks, t0):
        self.chunks = iter(chunks)
        self.buf = np.zeros(0, dtype=np.float32)
        self.t0 = t0
        self.eof = False

    def get(self, frm, length):
        """返回 (从 frm 起最多 length 秒的音频, 是否已到结尾)。"""
        drop = int(round((frm - self.t0) * SR))
        if drop > 0:
            self.buf = self.buf[drop:]
            self.t0 = frm
        need = int(length * SR)
        parts = [self.buf]
        have = len(self.buf)
        while have <= need and not self.eof:
            try:
                a = next(self.chunks)
            except StopIteration:
                self.eof = True
                break
            parts.append(a)
            have += len(a)
        if len(parts) > 1:
            self.buf = np.concatenate(parts)
        return self.buf[:need], self.eof and have <= need


def load_terms(path):
    if not path or not os.path.exists(path):
        return {}, []
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    return d.get("variants", {}), d.get("hotwords", [])


@lru_cache(maxsize=8)
def _variant_regex(items):
    alts = []
    for bad, good in sorted(items, key=lambda kv: -len(kv[0])):
        alt = re.escape(bad)
        if good.startswith(bad) and len(good) > len(bad):
            # 前缀保护：已是正确写法（如“珠玑巷”）时不再扩写成“珠玑巷巷”
            alt += "(?!" + re.escape(good[len(bad):]) + ")"
        alts.append(alt)
    return re.compile("|".join(alts)) if alts else None


def autocorrect(text, variants):
    """按错写→正写映射单遍替换：长词优先，替换结果不会被后续规则二次改写。"""
    hits = Counter()
    items = tuple(sorted((b, g) for b, g in variants.items() if b and b != g))
    pat = _variant_regex(items)
    if pat is None:
        return text, hits

    def sub(m):
        bad = m.group(0)
        good = variants[bad]
        hits[f"{bad}→{good}"] += 1
        return good

    return pat.sub(sub, text), hits


_CJK = r"[\u3400-\u9fff\uf900-\ufaff]"
_HALF2FULL = {",": "，", "?": "？", "!": "！", ";": "；", ":": "："}
_PUNCT_RE = re.compile(rf"(?<={_CJK})\s*([,?!;:])\s*|\s*([,?!;:])\s*(?={_CJK})")


def normalize_punct(text):
    """紧挨汉字的半角标点转全角（“回来以后,大家” → “回来以后，大家”），英文与数字里的不动。"""
    return _PUNCT_RE.sub(lambda m: _HALF2FULL[m.group(1) or m.group(2)], text)


def last_segment_end(seg_path):
    """segments.jsonl 中最后一条完整记录的 end；文件不存在或为空返回 None。"""
    if not os.path.exists(seg_path):
        return None
    end = None
    with open(seg_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                end = json.loads(line)["end"]
            except (ValueError, KeyError):
                continue
    return end


def trim_partial_line(seg_path):
    """中断可能留下没写完的最后一行：解析不了就截掉，完整但缺换行就补上换行。"""
    with open(seg_path, "rb+") as fh:
        data = fh.read()
        if not data or data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        try:
            json.loads(data[cut:])
            fh.write(b"\n")
        except ValueError:
            fh.truncate(cut)


def audio_fingerprint(path):
    return f"{os.path.basename(path)}:{os.path.getsize(path)}"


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
    ap.add_argument("--window", type=float, default=600.0,
                    help="每次送进模型的音频秒数；内存只随它增长，与节目总长无关")
    ap.add_argument("--fresh", action="store_true", help="忽略已有进度，覆盖 outdir 里的 segments.jsonl")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    seg_path = os.path.join(args.outdir, "segments.jsonl")
    done_path = os.path.join(args.outdir, "progress.json")
    start = args.start
    resume = False
    fp = audio_fingerprint(args.audio)
    prev, prev_end = {}, None
    if not args.fresh:
        if os.path.exists(done_path):
            with open(done_path, encoding="utf-8") as fh:
                prev = json.load(fh)
        prev_end = last_segment_end(seg_path)
    if prev_end is not None or prev:
        if prev.get("audio") != fp:
            raise SystemExit(f"{args.outdir} 里是另一份音频的进度（{prev.get('audio', '未知')}）："
                             "换一个 --outdir，或加 --fresh 覆盖")
        resume = True
        if os.path.exists(seg_path):
            trim_partial_line(seg_path)
        start = max(start, prev_end or 0.0, prev.get("next_start") or 0.0)
        print(f"[resume] 从 {start:.1f}s 继续（--fresh 可重新开始）", flush=True)
    with open(done_path, "w", encoding="utf-8") as fh:
        json.dump({"audio": fp, "next_start": start}, fh)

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
    windows = AudioWindows(iter_pcm(args.audio, start, args.end), start)
    windows.get(start, args.window)  # 先确认音频能解码，再动已有的 segments.jsonl
    out = open(seg_path, "a" if resume else "w", encoding="utf-8")
    t0 = time.time()
    n = 0
    flagged = 0
    corrections = Counter()

    def emit(seg, base):
        nonlocal n, flagged
        raw = seg.text.strip()
        if cc is not None:
            raw = cc.convert(raw)
        raw = normalize_punct(raw)
        text, hits = autocorrect(raw, variants)
        corrections.update(hits)
        rec = {
            "start": round(base + seg.start, 2),
            "end": round(base + seg.end, 2),
            "text": text,
            "avg_logprob": round(seg.avg_logprob, 3),
            "no_speech": round(seg.no_speech_prob, 3),
        }
        if re.search(r"[0-9A-Za-z]", text) or rec["avg_logprob"] < args.low:
            flagged += 1
            rec["review"] = True
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        n += 1
        if n % 50 == 0:
            el = time.time() - t0
            print(f"  {n} 段 / 走到 {rec['end']:.0f}s / {el:.0f}s / "
                  f"{(rec['end'] - begin) / max(el, 1e-9):.2f}x", flush=True)
        return rec["end"]

    begin = pos = start
    while True:
        audio, last = windows.get(pos, args.window)
        if len(audio) < SR // 2:
            pos += len(audio) / SR
            break
        segments, _ = model.transcribe(
            audio, language="zh", beam_size=args.beam,
            hotwords=" ".join(hotwords) if hotwords else None,
            initial_prompt="以下是普通话简体中文的转写。",
            vad_filter=True, condition_on_previous_text=False,
            no_speech_threshold=0.5, word_timestamps=False,
        )
        # 非最后一个窗口时，末段可能被窗口边界截断：丢掉它，下个窗口从前一段结尾重转
        pending, kept_end = None, None
        for seg in segments:
            if pending is not None:
                kept_end = emit(pending, pos)
            pending = seg
        if pending is not None and (last or kept_end is None):
            kept_end = emit(pending, pos)
        win_end = pos + len(audio) / SR
        pos = win_end if last or kept_end is None else kept_end
        with open(done_path, "w", encoding="utf-8") as fh:
            json.dump({"audio": fp, "next_start": round(pos, 2)}, fh)
        if last:
            break
    dur = pos - begin
    if n == 0 and dur < 0.5:
        out.close()
        print("[done] 没有剩余音频需要转写", flush=True)
        return
    out.close()
    wall = time.time() - t0
    print(f"[done] {n} 段，{dur:.0f}s 音频用 {wall:.0f}s（{dur / max(wall, 1e-9):.2f}x 实时），"
          f"复核 {flagged} 段，自动订正 {sum(corrections.values())} 处", flush=True)


if __name__ == "__main__":
    main()
