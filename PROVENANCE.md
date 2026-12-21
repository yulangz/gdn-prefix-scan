# 来源、许可与发布条件

这是一个独立的本地发布候选。代码、文档、数据都尚未获得本仓库授予的开源许可。`LICENSE` 只说明当前状态。`NOTICE` 记录外部依赖的归属和许可入口。

## 独立建仓的依据

- GDN 的串行优化和树形扫描来自同一实验快照 `1f67b5ecd7feea38ffa345ad4e951759a944cf46`。内核通过自有的 `stage` 接口操作段矩阵，编译时只用 CUDA 头文件和 C++ 标准库。运行独立扫描不需要 Frontend 的源码或二进制扩展。
- [来源索引](docs/origins.csv) 列出原始相对文件名、SHA-256、目标文件及关系。`unchanged` 为原样保留，`adapted` 包括摘取必要段、调整包含关系或校准调度表，`reimplemented` 为按行为重新实现，`reference` 用于核对参数、误差或实验条件。另有 3 个 comparison-only 条目用于编译比对，均未收录源文件。19 个条目的原始字节均与准备时工作树的对应文件一致。
- `pair_scan.cuh` 提取 FP32 链和树所需模板，`quad_float.cu` 使用同一入口，`tmem_tile.cuh` 只保留 TMEM 路径需要的原子操作。`quad_warp.cu`、`quad_tmem.cu` 和 `quad_kernel.cuh` 保留 v2 的实际计算路径。未引入实验框架中的旧版对照、缓存或无关模型代码。`graph.cc` 重新实现依赖保持和节点替换，`plans.py` 保留原校准菜单。
- 新增的 PyTorch 逐 token 参考、分段示例、独立梯度接口、公开 Frontend 组合、离线构建与校验工具在本次整理中编写。历史对照入口按固定实验的图捕获和测量协议重写。没有复制 NVIDIA 的 cuDNN 实现或 CUTLASS DSL 算子。
- [数据索引](results/sources.csv) 覆盖原始实验的三个表。导出只取指定记录与字段。输入文本、模型权重、投影张量、运行日志、编译产物和原仓历史都不在交付树内。

源快照顶层没有可确认适用于上述代码及表格的开源许可。检查相关实现的提交 `80af31c`、`5454dae`、`7ed60c3`、`1f67b5e`，作者字段只有通用账户 `root`。该字段不足以确定自然人作者、雇佣归属或再分发授权。所选实验内核和调度文件没有发现可直接沿用的第三方授权头。不能由此推出权利已归项目所有。本仓库首次提交使用本地整理身份，仅标记打包操作。

## 外部依赖边界

| 依赖 | 用法与取证 |
| --- | --- |
| [cuDNN Frontend 固定版本](https://github.com/NVIDIA/cudnn-frontend/tree/c77075bc5e7b239fedf8848aa263c5cb738beab4) | 比对实用环境的 `python/cudnn` 和归档，3,899 个常规文件逐字节一致。另有指向 [1.35.1 wheel](https://pypi.org/project/nvidia-cudnn-frontend/1.35.1/) 扩展的符号链接，扩展内容已核对。详见 [安装与摘要](docs/frontend.md)。未改上游文件，无需维护补丁 |
| Frontend 的公开与内部调用 | 公开入口使用三个 GDN API。实验入口短暂修改进程内 Python 绑定并替换 CUDA 图副本的链节点。`piece_chain.py`、`gdn_engine.py`、`ops/gdn.py` 来自公开源码，内部结构没有稳定接口保证。无需私有内核仓库 |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE)、[CUTLASS DSL](https://pypi.org/project/nvidia-cutlass-dsl/4.9.0/) | 由运行者自行安装。编译扩展和 DSL wheel 的条款按各自分发物核对 |
| [CUDA Toolkit](https://docs.nvidia.com/cuda/eula/index.html)、[cuDNN 后端](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html) | 外装工具链及运行库。它们的许可与 Frontend 源码许可分别适用。仓库不含驱动、后端库、CUDA 头文件、链接后的二进制或预编译内核 |

固定版 Frontend 的[许可清单](https://github.com/NVIDIA/cudnn-frontend/blob/c77075bc5e7b239fedf8848aa263c5cb738beab4/LICENSING.md) 和 [NOTICE](https://github.com/NVIDIA/cudnn-frontend/blob/c77075bc5e7b239fedf8848aa263c5cb738beab4/NOTICE) 按文件管理归属。所核对的三个 Python 接口文件带 NVIDIA CORPORATION & AFFILIATES 的 Apache-2.0 头，上游树还包含 MIT、BSD-3-Clause 等条款。外部下载应保留完整许可文件。若未来复制上游文件、发布二进制或重新分发依赖，需要按实际纳入内容重新核查授权和 notices。

## 公开前由权利方决定

1. 补齐原作者、机构权属、贡献者授权和适用专利条款。核对代码与汇总数表的可分发范围，包括历史输入、模型和基准结果的公开条件。
2. 确定项目代码、文档及数据的许可与署名，更新 `LICENSE`、`NOTICE`、包元数据和本说明。当前的 `Private :: Do Not Upload` 标记用于避免误上传。
3. 在获得授权的匹配硬件上验证独立正反扫描、公开 GDN 前后向、历史图替换及新计时。对照 [实验口径](docs/experiments.md)，分别记录合成数据与历史样本结果。当前整理版没有运行 GPU 测试。

## 核对移植后的内核

持有获授权源快照时，在本仓库运行 `python tools/compare_ptx.py /path/to/source`。脚本先检查索引内的 CUDA 源文件哈希，再用相同的 NVCC 和 v2 开关分别生成 PTX。对每个保留入口，只规范空白和编译器分配的局部基本块标签前缀，再按同名入口比较。原始编译单元还带有其他未使用的内核。

本次用 NVCC 13.0.88 核对了 74 个入口，FP32 为 19 个，warp MMA 为 39 个，TMEM 为 16 个。该检查不涵盖主机代码、设备机器码、运行时调度、数值或性能。
