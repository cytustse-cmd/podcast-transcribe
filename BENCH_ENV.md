# 实测环境（benchmark 前提）

本仓库所有速度数字都产自下面这台机器。**换了硬件，结论要重算**——尤其有 GPU 时。

采集日期：2026-12-07
采集方式：`python3 env_report.py`（同仓，无第三方依赖）

## 一、机器规格

| 项 | 值 |
|---|---|
| CPU | Intel Xeon Platinum 8581C @ 2.30 GHz |
| 指令集 | AVX-512F / AVX2 / FMA / F16C |
| `os.cpu_count()` | 5 |
| **cgroup CPU 配额** | **4.0 核**（`cpu.max = 400000 100000`）← 实际可用 |
| **内存上限** | **3.95 GiB**（`memory.max`；宿主机 `MemTotal` 报 5.92 GiB）|
| GPU | 无（无 `/dev/nvidia*`，无 `nvidia-smi`）|
| 系统 | Debian GNU/Linux 13 (trixie)，kernel 6.18.62 |
| Python | 3.12.14 |
| 计算类型 | `int8`（CTranslate2 CPU 路径）|

依赖版本：

| 包 | 版本 |
|---|---|
| faster-whisper | 1.2.1 |
| CTranslate2 | 4.9.2 |
| av（PyAV，用于解码，无需 ffmpeg） | 12.0.0 |
| numpy | 2.5.5 |
| onnxruntime | 1.32.0 |
| opencc-python-reimplemented | 0.1.7 |

## 二、这三个数字直接决定了三条结论

1. **4.0 核配额 → 线程数不要超过 4。**
   `threads=5` 反而比 `threads=4` 慢 14%（300 s 切片：150.0 s vs 131.5 s）。`os.cpu_count()` 返回 5 会误导人，cgroup 配额才是真上限。

2. **3.95 GiB → 批量推理必然 OOM。**
   medium int8 单实例常驻约 1.5 GiB；`BatchedInferencePipeline(batch_size=8)` 直接 `Killed`。想用批量，内存至少 16 GiB。
   整段音频一次送入也会 OOM：2 小时音频峰值 4.2 GB 被杀；`transcribe_fast.py` 因此按 600 秒分窗，同一音频峰值降到 2.35 GB。

3. **有 AVX-512F 不等于能吃到它。**
   CTranslate2 的 int8 CPU kernel 主要走 AVX2 路径，倍速不能按指令集宣传值外推。

## 三、外推规则

| 换到什么机器 | 预期变化 |
|---|---|
| 同代服务器 CPU，8–16 核 | 单核效率接近，并行度更高，倍速大致随核数上升，直到内存带宽成瓶颈 |
| 消费级桌面 CPU（如 8 核 Zen4/13 代酷睿） | 单核性能更好，小模型倍速通常优于本机 |
| NVIDIA GPU（≥8 GB 显存） | 结论全部重排：`large-v3` + `float16` + batch 常见 30× 以上，本仓库的"turbo 更划算"结论不再成立 |
| Apple Silicon | faster-whisper 仍走 CPU（无 Metal 后端）；想用 GPU 需换 mlx-whisper 或 whisper.cpp 的 Metal 构建 |

## 四、复现本次 benchmark

```bash
# 1. 环境自检，确认配额与依赖一致
python3 env_report.py

# 2. 建模切片（300 s，16 kHz 单声道 WAV）
#    任意 5 分钟素材均可，精度指标需要人工校订稿作参照

# 3. 横评（结果写 bench/results.jsonl）
cd bench
for t in a b c d h i l m j; do python3 bench.py $t; done

# 4. 整集端到端
python3 transcribe_fast.py 音频.m4a --outdir out \
    --model large-v3-turbo --beam 1 --threads 4
```

对比精度（CER）时务必先做繁简折叠，否则繁简差异会污染指标——这一点在 `README.md` 第三节第 1 条有实测说明。
