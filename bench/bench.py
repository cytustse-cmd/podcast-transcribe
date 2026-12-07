"""横评台：同一素材、同一机器上比对 faster-whisper 的模型/参数组合。

    export BENCH_AUDIO=/path/to/slice.wav     # 必需，16 kHz 单声道
    export BENCH_REF=/path/to/edited.txt      # 可选，人工校订稿（纯文本），给了才算 CER
    export BENCH_PROMPT="术语、人名、地名"      # 可选，initial_prompt

    python3 bench.py d          # 名字见 CONFIGS
    python3 bench.py list       # 列出全部配置
    python3 bench.py help

结果追加写入 results.jsonl；每组的转写文本存为 out_<name>.txt。
"""
import json
import os
import sys
import time

import av
import numpy as np

BENCH = os.path.dirname(os.path.abspath(__file__))
SHEET = os.path.join(BENCH, "results.jsonl")
AUDIO = os.environ.get("BENCH_AUDIO", os.path.join(BENCH, "slice300.wav"))
REF_PATH = os.environ.get("BENCH_REF")
PROMPT = os.environ.get("BENCH_PROMPT", "")
WINDOW = os.environ.get("BENCH_WINDOW", "")  # 形如 "0,300"，配合带时码的参考稿

TRANS = dict(language="zh", vad_filter=True, condition_on_previous_text=False,
             no_speech_threshold=0.5)

CONFIGS = {
    "a": dict(model="medium", beam=5, threads=4),
    "b": dict(model="medium", beam=5, threads=5),
    "c": dict(model="medium", beam=1, threads=5),
    "d": dict(model="small", beam=1, threads=5),
    "l": dict(model="medium", beam=3, threads=4),
    "h": dict(model="large-v3-turbo", beam=1, threads=4),
    "i": dict(model="large-v3-turbo", beam=5, threads=4),
    "m": dict(model="large-v3-turbo", beam=3, threads=4),
    "e": dict(model="medium", beam=1, threads=4, batched=8),
    "f": dict(model="medium", beam=1, threads=4, batched=16),
    "j": dict(cascade=("small", 1, "medium", 5)),
}


def load_audio(path, sr=16000):
    c = av.open(path)
    s = c.streams.audio[0]
    res = av.AudioResampler(format="s16", layout="mono", rate=sr)
    out = []
    for f in c.decode(s):
        for rf in res.resample(f):
            out.append(rf.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32) / 32768.0


def norm(t):
    t = re_sub_brackets(t)
    return "".join(ch for ch in t if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def re_sub_brackets(t):
    import re
    t = re.sub(r"〖[^〗]*〗", "", t)
    return re.sub(r"（[^）]*）", "", t)


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        left = i
        for j, cb in enumerate(b):
            v = prev[j] + (ca != cb)
            if prev[j + 1] + 1 < v:
                v = prev[j + 1] + 1
            left += 1
            if left < v:
                v = left
            cur.append(v)
            left = v
        prev = cur
    return prev[-1]


def fold(s):
    try:
        from opencc import OpenCC
        return OpenCC("t2s").convert(s)
    except Exception:
        return s


def reference():
    """读取人工校订稿。若带 **[mm:ss]** 时码且设置了 BENCH_WINDOW，只取窗口内部分，
    否则整篇使用（此时参照稿必须与待测音频等长）。"""
    if not REF_PATH or not os.path.exists(REF_PATH):
        return None
    raw = open(REF_PATH, encoding="utf-8").read()
    import re
    entries = re.findall(r"\*\*\[(\d{2}):(\d{2})\]\*\*\s*(.+)", raw)
    if entries and WINDOW:
        lo, hi = (float(x) for x in WINDOW.split(","))
        parts = []
        for mm, ss, line in entries:
            t = int(mm) * 60 + int(ss)
            if lo <= t < hi:
                parts.append(line)
        raw = "".join(parts)
    return norm(fold(raw))


def score(text, ref):
    if ref is None:
        return None
    hyp = norm(fold(text))
    d = lev(hyp, ref)
    return dict(cer=round(d / max(1, len(ref)), 4), ref_chars=len(ref), hyp_chars=len(hyp))


def record(rec, tag, txt):
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    with open(SHEET, "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    open(os.path.join(BENCH, f"out_{tag}.txt"), "w").write(txt)


def run(tag, model, beam, threads, batched=0, prompt=None):
    from faster_whisper import WhisperModel
    t0 = time.time()
    m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads)
    load = time.time() - t0
    audio = load_audio(AUDIO)
    dur = len(audio) / 16000
    t1 = time.time()
    kw = dict(beam_size=beam, initial_prompt=prompt or None, **TRANS)
    if batched:
        from faster_whisper import BatchedInferencePipeline
        segs, _ = BatchedInferencePipeline(model=m).transcribe(audio, batch_size=batched, **kw)
    else:
        segs, _ = m.transcribe(audio, **kw)
    text, n = [], 0
    for s in segs:
        text.append(s.text)
        n += 1
    txt = "".join(text)
    wall = time.time() - t1
    rec = dict(tag=tag, model=model, beam=beam, threads=threads, batched=batched,
               prompt=bool(prompt), load_s=round(load, 1), wall_s=round(wall, 1),
               audio_s=round(dur, 1), speedup=round(dur / wall, 2), segments=n,
               chars=len(txt))
    rec.update(score(txt, reference()) or {})
    record(rec, tag, txt)


def run_cascade(tag, thr=-0.7, first=("small", 1), second=("medium", 5), threads=4):
    from faster_whisper import WhisperModel
    audio = load_audio(AUDIO)
    t0 = time.time()
    m1 = WhisperModel(first[0], device="cpu", compute_type="int8", cpu_threads=threads)
    segs = list(m1.transcribe(audio, beam_size=first[1],
                              initial_prompt=PROMPT or None, **TRANS)[0])
    flagged = [s for s in segs if s.avg_logprob < thr]
    del m1
    m2 = WhisperModel(second[0], device="cpu", compute_type="int8", cpu_threads=threads)
    fixed = {}
    for s in flagged:
        a = audio[int(s.start * 16000):int(s.end * 16000)]
        if len(a) < 16000 * 0.3:
            continue
        out = list(m2.transcribe(a, beam_size=second[1],
                                 initial_prompt=PROMPT or None, **TRANS)[0])
        fixed[id(s)] = "".join(x.text for x in out)
    txt = "".join(fixed.get(id(s), s.text) for s in segs)
    wall = time.time() - t0
    dur = len(audio) / 16000
    rec = dict(tag=tag, model=f"{first[0]}->{second[0]}", beam=second[1], threads=threads,
               batched=0, prompt=bool(PROMPT), wall_s=round(wall, 1), audio_s=round(dur, 1),
               speedup=round(dur / wall, 2), segments=len(segs), flagged=len(flagged),
               chars=len(txt))
    rec.update(score(txt, reference()) or {})
    record(rec, tag, txt)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("help", "-h", "--help"):
        print(__doc__)
        return
    if sys.argv[1] == "list":
        for k, v in CONFIGS.items():
            print(k, v)
        return
    if not os.path.exists(AUDIO):
        sys.exit(f"找不到音频：{AUDIO}（用 BENCH_AUDIO 指定 16 kHz 单声道 WAV）")
    name = sys.argv[1]
    cfg = CONFIGS.get(name)
    if not cfg:
        sys.exit(f"未知配置 {name}，用 `python3 bench.py list` 查看")
    if "cascade" in cfg:
        f, fb, s, sb = cfg["cascade"]
        run_cascade(f"J_cascade_{f}_to_{s}", first=(f, fb), second=(s, sb))
    else:
        tag = f"{name}_{cfg['model']}_b{cfg['beam']}_t{cfg['threads']}"
        run(tag, cfg["model"], cfg["beam"], cfg["threads"],
            batched=cfg.get("batched", 0), prompt=PROMPT)


if __name__ == "__main__":
    main()
