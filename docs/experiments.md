# 实验口径与复现

## 核算既有数据

```bash
python tools/reproduce.py --csv comparison.csv
```

该命令只使用标准库和包内表格，校验 SHA-256、样本数、切段、各阶段加和、校准候选、冻结配置及精度覆盖，输出 48 个形状和任务的结果。所有倍率从未舍入的 `ms` 计算。`native_over_mixed3` 等于原生耗时除以 BF16×3 混合树耗时。若加速比为 r，耗时下降百分比为 `100 × (1 − 1/r)`。

- 单序列、维度 K=V=128，每个本地分片 2 个 Q/K 头，2、4 或 8 个值头。`h` 是值头数，`k` 是序列长度除以 1024。覆盖 8K、16K、32K、64K、128K、256K、512K、1024K。`F` 为纯前向，`FB` 为前向加反向。没有单列纯反向。
- 历史输入来自模型投影，前后向计时不包含生成输入、校准、编译和捕获。`orig` 是对应形状和任务的 cuDNN 原生图。表中比较的是完整 GDN 调用，不含整层其他算子或跨设备通信。
- 原始实验路径以快照 `1f67b5ecd7feea38ffa345ad4e951759a944cf46` 为准。[sources.csv](../results/sources.csv) 记录相对路径、源表和导出表哈希、条数。导出表 `record` 为原表 CSV 逻辑行号，表头记作 1。仓库只包含筛选后的汇总数据。已有合法原表副本时可执行 `python tools/export.py /path/to/tables/quad/v2 new-export`，将三个 CSV 和来源索引与 `results/` 比对，另将 `frozen.csv` 与 `gdn_scan/frozen.csv` 比对。

| 表 | 条数 | 字段与解释 |
| --- | ---: | --- |
| [detail.csv](../results/detail.csv) | 1,200 | `hold` 的 25 个标签。`ms` 为随机交错 CUDA Event 重放中位数，`n` 为重复次数，`alias` 表示同配置共用测量 |
| [cal.csv](../results/cal.csv) | 22,176 | 各切分与调度的初测、复测中位数（ms）。`n` 为实际段数，空的 `confirmed` 表示未入围 |
| [accuracy.csv](../results/accuracy.csv) | 12,000 | `oracle` 试验，`n` 为段数。`stock` 对照原生，`fp64` 对照逐 token FP64 递推及其梯度 |
| [frozen.csv](../gdn_scan/frozen.csv) | 1,200 | 运行时直接使用的标签、切分预算和调度。`cap=0` 表示原生切分规则 |

`detail.csv` 里的 `edge_us`、`gpu_us` 等来自独立的 profiler 统计，单位 µs。`edge_us` 为上扫、根、下扫和打包或转置等链上工作之和，`gpu_us` 还包含摘要、段内计算、重算及其余内核。用两者之比分析段间占比，不能把 profiler 分项当成 CUDA Event 的端到端耗时。`tmp_MiB` 为扫描临时区，`mm` 和 `span_bound` 是工作量及关键路径的模型计数。

相对误差按每个张量的 `‖候选 − 参考‖₂ / ‖参考‖₂` 计算，参考范数接近零时设下界。F 覆盖 O 和 HT，FB 还覆盖 dQ、dK、dV、dG、dBeta、dH0。2/2、64K 纯前向的 O 相对 FP64 误差为原生 0.001844、FP32 树 0.001846、BF16×3 混合树 0.001845。这里只报告该样本，单个输出的误差不能代表末态和所有梯度。FP32 指段间实现，Q、K、V 和 beta 仍为 BF16。

## 怎样冻结配置

以 64 个 token 为一个 chunk。给定段数上限 C，常规段长为 `64 × ceil(16k / C)`，末段按实际余量截断。例如 64K、C=48 的常规段长为 1,408，实际 47 段，末段 768。`official=True` 表示使用原生切分。相同切分下也能更换扫描内核。

- `S` 为串行、`T` 为树形、`H` 为 FP32 根混合树。前缀 `fp32`、`tf32`、`bf3`、`bf9` 指计算方式。后缀 `0` 固定为原生切分，仍允许选择该切分下的调度。
- 每个形状和任务使用 7 种不同切分，FP32 有两类，其他三种精度各有三类。每类每个切分测 6 套调度，共 462 个候选。每组按初测中位数选一套，77 套入围配置再交错复测。按复测中位数为每类锁定切分与调度，再测独立输入。
- `fp32.SatT` 取 FP32 树选定的切分，使用该切分下的串行入围配置。`fp32.TatS` 做反向配对。`serial_same_cut_over_tree` 的分子为 `fp32.SatT`，分母为 `fp32.T`。`serial_over_mixed3` 用各自独立调优的 `fp32.S` 除以 `bf3.H`，切分、精度和调度均可不同。
- `calibrated_mixed_family` 比较三种混合树的校准复测值。8K–256K 的入选者均为 `bf3.H`。导出结果的 `mixed3_us` 始终指 `bf3.H`，不会随测试集结果改选。

## 在目标 GPU 上复测

[准备 Frontend](frontend.md) 后，从短序列开始。输出路径需为新文件。`--heads` 取值 2、4、8，`--k` 取上表长度的 K 数。默认使用历史冻结配置。

```bash
python -m gdn_scan.benchmark --engine public --heads 2 --k 8 --task FB --methods orig,fp32.S,fp32.T,bf3.H --json public-fb.json
python -m gdn_scan.benchmark --engine graph --heads 2 --k 64 --task F --methods orig,fp32.S0,fp32.S,fp32.T,fp32.SatT,bf3.T,bf9.T,bf3.H,bf9.H --json graph-f.json
python -m gdn_scan.benchmark --engine graph --heads 2 --k 64 --task FB --retune --json graph-retuned.json
```

新实验对归一化随机 Q、K、随机 V、`−0.015 × sigmoid(z)` 的 log 门、sigmoid 系数及随机初态做比较。随机变量来自标准正态，初态标准差为 0.04。默认输入种子 123。`--retune` 仅用于图替换模式，校准输入种子加 88091。结果 JSON 包含候选中位数、入围标记（重调时）、各方法的时间样本、与原生逐张量的相对误差和环境字段。用 `--reps` 覆盖测试重复数。合成输入支持独立复测算法和计时流程，无法重建原模型输入。

初测、复测、最终测试分别预热 3、2、4 轮。`k × h ≥ 1024` 时初测和复测使用 5 与 9 轮，否则用 9 与 15 轮。测试先判断 `k=128` 时用 41 轮，其他形状按 `k × h` 达到 4096、1024 或更小依次用 15、23、31 轮。每轮随机打乱方法次序，使用 CUDA Event 计时并在轮末同步。输入和上游梯度固定。长序列下多个图池、输入和梯度可能占用大量显存，可用 `--methods` 缩小对照集合。重调仍需运行全部候选。
