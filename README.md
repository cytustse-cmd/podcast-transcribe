# 转录提速：实测结论

测试机：**4.0 核配额 / 3.95 GiB / 无 GPU / AVX-512F**（int8，容器内 cgroup 限制）。
完整规格与外推规则见 [BENCH_ENV.md](BENCH_ENV.md)，自检命令 `python3 env_report.py`。
测试素材：一期 34 分 57 秒的播客（单人中文独白 + 环境音）。**音频与逐字稿因版权不入库**，复现请自备素材，按同长度切片即可对齐下面的数字。
精度指标：CER = 字符错误率，对照人工校订稿（**已用 OpenCC t2s 统一字形**，否则繁简差异会污染指标）。

## 一、模型与参数横评（300 秒切片，同机同素材）

| 配置 | 耗时 | 倍速 | CER |
|---|---|---|---|
| medium / beam5 / 4 线程 | 131.5 s | 2.28× | **9.83%** |
| medium / beam5 / 5 线程 | 150.0 s | 2.00× | 9.83% |
| medium / beam3 / 4 线程 | 121.9 s | 2.46× | 12.76% |
| medium / beam1 / 5 线程 | 78.6 s | 3.82× | 13.05% |
| large-v3-turbo / beam1 / 4 线程 | 49.6 s | **6.05×** | 14.80% |
| large-v3-turbo / beam5 / 4 线程 | 56.5 s | 5.31× | 15.09% |
| large-v3-turbo / beam3 / 4 线程 | 77.9 s | 3.85× | 15.68% |
| small / beam1 / 5 线程 | 46.4 s | 6.46× | 17.04% |
| small→medium 级联（avg_logprob 门控） | 54.1 s | 5.54× | 23.37% |

## 二、整集验证（2097 秒全量）

| 方案 | 实际耗时 | 倍速 | CER |
|---|---|---|---|
| medium / beam5 / 4 线程 | ≈ 920 s | ≈ 2.3× | 7.74% |
| large-v3-turbo / beam1 / 4 线程 | 334 s | 6.27× | 11.67% |
| turbo 全量 + 分歧窗口 medium 重解（26% 音频） | 821 s | 2.55× | 12.28% |

## 三、被证伪的四件事

1. **多线程越多越快**：5 线程比 4 线程慢 14%（150.0 s vs 131.5 s）。`os.cpu_count()` 报 5，但 cgroup 配额只有 4.0 核，多开的线程只是互相抢。
2. **批量推理（BatchedInferencePipeline）**：batch=8 直接 `Killed`。容器内存上限 3.95 GiB，medium int8 单实例已占约 1.5 GiB；要玩批量请上 16 GiB。
3. **beam 越大越准**：turbo 上 beam3/beam5 都比 beam1 慢且 CER 更差（15.68% / 15.09% vs 14.80%）。中文口语长独白上，beam 收益被切分差异抵消。
4. **级联：便宜的模型全量 + 只重解可疑段**：两种门控都失败。
   - `avg_logprob < -0.7`：整集 981 段里只有 12 段触发，且同值扎堆（中位数 −0.14），完全不能用来定位错处。
   - 两遍分歧门控：28% 的短片段重解反而更慢（555 s 音频花 487 s，短片段 VAD 与加载开销吃掉收益），拼回去后 CER 从 11.67% 升到 12.28%。

## 四、真正省人工的四件事

1. **简繁统一（OpenCC t2s）**：medium 原始输出里繁体字占比 2.2%，局部段落可达 11%，small 达 11.6%。上一版听写稿“统一为简体”这道工序，机器可以直接做掉。
2. **专名词典自动订正**：在 8767 字真实输出上命中 15 处 / 7 类（朱鸡巷×6、朱吉祥×3、破地狱×2、书大招风、梁继超、星惠、真江）。带前缀保护，避免把“珠玑”误扩成“珠玑巷巷”。
3. **半角标点归一**：紧挨汉字的 `, ? ! ; :` 自动转全角，英文与数字（如 `10:30`、`1.2,`）不动。
4. **hotwords 取代 initial_prompt**：faster-whisper 1.2 的 `hotwords=` 对每个窗口生效；把术语塞进 `initial_prompt` 会在低能量段诱发复读（实测出现“五号五号五号……”）。

## 五、怎么选

- 要**能发表的逐字稿**：`medium / beam5 / 4 线程`，整集约 15 分钟，CER 7.7%，再走 t2s + 词典 + 人工过一遍。
- 要**底稿 / 字幕 / 先看内容**：`large-v3-turbo / beam1 / 4 线程`，整集约 5.5 分钟，CER 11.7%，误差集中在专名（许知远→徐志远、珠玑巷→朱星雄），靠词典与人工补。
- 有 GPU 的话上述关系不成立，直接 `large-v3` + `float16` + 批量，通常能到 30× 以上。

## 六、用法

```bash
pip install -r requirements.txt          # faster-whisper / PyAV / OpenCC
python3 env_report.py                    # 先看本机核数配额，决定 --threads
python3 transcribe_fast.py your.m4a --outdir out \
    --model large-v3-turbo --beam 1 --threads 4
python3 make_review.py out/segments.jsonl out
```

产出：`segments.jsonl`（逐段，含 avg_logprob 与 review 标记）、`blocks.txt`（约 25 秒一块的阅读稿）、`review.md`（需人工看的段）。
`terms.json` 放热词与错写映射；改完词典可用 `python3 fixterms.py out/segments.jsonl` 不加载模型直接验证命中。

**长节目与内存**：音频按 `--window`（默认 600 秒）分窗流式解码、逐窗送模型，内存不随节目时长增长。实测（Docker `--cpus 4 --memory 3.95g`，turbo / beam1 / 4 线程）：

| 音频时长 | 旧版（整段送入） | 现版（600 秒分窗） |
|---|---|---|
| 15 分钟 | 峰值 3.06 GB | — |
| 2 小时 | 峰值 4.2 GB，被 OOM `Killed` | 峰值 2.35 GB，1901 s 跑完（3.79×） |

窗口边界处的末段会丢弃并从上一段结尾重转，避免把一句话切成两半。

**续跑**：中断后用同样的命令重跑即可，会从 `segments.jsonl` 最后一段的结束时间接着转；`--start/--end` 可分段跑，结果追加到同一文件。要从头来加 `--fresh`。

**开发**：`pip install -r requirements-dev.txt && ruff check . && pytest -q`（单测不需要下载模型）。

脚本：`transcribe_fast.py`（主流水线）、`env_report.py`（环境自检，出 JSON 便于贴 issue 对比）、`make_review.py`（成稿整理）、`fixterms.py`（词典订正验证）、`bench/bench.py`（横评台，需要自备切片与参考稿）、`bench/cascade_full.py`（级联实验，结论为不采用）。

## 许可

代码以 [MIT](LICENSE) 协议开源。音频与逐字稿不在仓库内，不受此协议覆盖。
