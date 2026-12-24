# GDN Prefix Scan

当值头很少时，Gated DeltaNet 的段间递推怎么并行？这里保留两条可直接比较的路径。串行版按状态矩阵的行拆分工作，树形版先合并相邻段，再并行回填各段的入口状态。两者共用同一套段变换和反向递推接口。

**本地发布候选，采用 [Apache License 2.0](LICENSE)。** 当前整理版已完成 CPU 测试和 `sm_103a` 离线编译。新封装、GPU 数值及计时尚待真机验证。历史计时来自既有实验。权属、第三方依赖和发布前检查见 [来源与许可](PROVENANCE.md)。

| 入口 | 用途 | 依赖 |
| --- | --- | --- |
| `gdn_scan.gdn` | 单序列 GDN、逐 token 对照、分段前向和梯度 | PyTorch |
| `gdn_scan.scan.exclusive_scan` | 独立段间扫描，支持一阶梯度 | PyTorch，原生路径另需 CUDA |
| `gdn_scan.frontend` | 用公开的 GDN 摘要和前后向 API 拼接整算子 | 外装 cuDNN 和 Frontend |
| `gdn_scan.frost` | 按历史实验的方法替换图副本中的递推节点 | 固定版 Frontend 的内部接口，限实验 |

## 在 CPU 上开始

在仓库根目录运行。需要 Python 3.10+，已安装 PyTorch 时可在隔离环境里使用 `python -m pip install --no-build-isolation --no-deps .`。只核算历史数据时，最后一行仅需标准库。

```bash
python -m pip install '.[test]'
python -m examples.minimal
python -m gdn_scan.check
python -m pytest -q
python tools/reproduce.py
```

[最小示例](examples/minimal.py) 用 23 个 token 切出 6 段，末段只有 3 个 token。它把输出、末态和六个输入的梯度逐一与直接递推比较。

```python
import torch
from gdn_scan.gdn import sample, segmented

x = sample()
out, final = segmented(*x, span=4, plan="tree")
grads = torch.autograd.grad(out.square().mean() + final.square().mean(), x)
print(out.shape, final.shape, len(grads))
```

## 在 CUDA 上运行独立内核

目标为 Linux x86-64、CUDA Toolkit 13、C++17、`sm_103a`。首行可以在没有 GPU 或驱动的主机上执行，生成的库默认放在用户缓存。后两行需要匹配的 GPU 和 CUDA 版 PyTorch。

```bash
python -m gdn_scan.build
python -m gdn_scan.check --cuda
python -m gdn_scan.check --cuda --rounds 51
```

`--rounds` 只计 19 段、2 个头的前向扫描。`serial` 和 `tree` 用 FP32，`bf16x3`、`bf16x9` 使用分解乘积，`mixed`、`mixed9` 使用 FP32 树根。还保留了 `tf32`。在 PyTorch 参考实现中，预设只控制分组，不模拟 Tensor Core 舍入。[内核接口与调度](docs/kernels.md) 列出形状、工作区和限制。

## 对照 cuDNN

先按 [可选依赖与图适配](docs/frontend.md) 配置环境。以下命令分别检查短序列梯度、公开接口的整算子计时和历史图替换路径的 F+B 计时。

```bash
python -m gdn_scan.check --cuda --frontend
python -m gdn_scan.benchmark --engine public --heads 2 --k 8 --task F
python -m gdn_scan.benchmark --engine graph --heads 2 --k 64 --task FB --json gdn-fb.json
```

两种入口都用可复现的合成输入。`public` 会重新构造分段调用，`graph` 保留原图其他阶段。两者的开销不能混用。新基准输出计时样本和相对原生结果的误差，不会自动选取测试集最快值。

## 从历史结果看边界

2/2、64K、纯前向的整算子中位耗时如下。2/2 指本地 Q/K 头数和 V 头数都为 2。

| 方法 | 实际段数 | 耗时（µs） | 原生耗时 / 本方法耗时 |
| --- | ---: | ---: | ---: |
| cuDNN 原生 | 64 | 197.984 | 1.000× |
| 调优 FP32 串行 | 47 | 153.216 | 1.292× |
| 调优 FP32 树 | 47 | 154.976 | 1.278× |
| BF16×3 混合树 | 64 | 145.696 | 1.359× |

混合树相对原生耗时下降 26.4%，相对调优串行加速 1.052×、耗时下降 4.9%。两组对比同时涉及切分或计算精度。固定为 47 段、统一 FP32 后，串行耗时除以树耗时是 0.989，串行略快。2/8、16K 的纯前向中，混合树相对原生也只有 0.935×。小头数提供了优化空间，具体方案仍需按形状验证。

[实验口径与复现](docs/experiments.md) 说明配置冻结、误差参考、分项计时、数据索引和复测方法。包内不含模型、输入张量、第三方源码、驱动或预编译库。
