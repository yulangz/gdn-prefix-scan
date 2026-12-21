# 内核与分段接口

## 有序仿射扫描

把一个头的状态写成行向量矩阵 `X[V,K]`，一段的变换写成 `X ↦ X M + B`。先做段 1 再做段 2，合并结果为 `(M₁ M₂, B₁ M₂ + B₂)`。实数下可以重新分组，顺序不能交换，浮点结果也会随分组变化。`exclusive_scan` 返回每段**进入时**的状态，因此恰好有 P 项，最后一段的出口不在返回值里。

```python
import torch
from gdn_scan.scan import exclusive_scan

m = torch.eye(128, device="cuda").repeat(19, 2, 1, 1).requires_grad_()
b = torch.randn_like(m, requires_grad=True)
seed = torch.zeros_like(b[0], requires_grad=True)
x = exclusive_scan(m, b, seed, plan="mixed", backend="cuda")
dm, db, dseed = torch.autograd.grad(x.square().mean(), (m, b, seed))
```

- `M[P,H,K,K]`、`B[P,H,V,K]`、`seed[H,V,K]` 必须同设备同类型。PyTorch 路径接受 FP32 与 FP64。CUDA 路径限定 FP32 且 K=V=128，要求 16 字节对齐，必要时转换为连续张量。
- `gdn.segmented` 将单序列 `Q,K[T,Hqk,K]`、`V[T,Hv,V]`、`g,beta[T,Hv]` 和初态 `[Hv,V,K]` 转换成摘要。Hv 必须是 Hqk 的整数倍。`g` 是自然对数衰减，`beta` 已转换为更新系数。输出按 `1/√K` 缩放。尾段不足时补恒等更新。逐 token 的 `gdn.recurrent` 独立计算相同方程。
- 反向从末段向前传播，读入转置的 M。前缀输出梯度是反向递推的加项。独立扫描的末端种子为零，整算子的末端种子来自末态梯度。原生路径只支持一阶反传，低精度路径按原递推传播梯度，不对量化舍入求导。
- `gdn.segmented(..., backend="cuda")` 只把扫描交给原生内核。摘要和段内重放仍由 PyTorch 计算，主要用于验证。长序列整算子请使用 [Frontend 接口](frontend.md)。

## 串行、树与混合计算

串行方案沿段号顺序推进，把 V 维切成窄行块，让不同 CTA 同时处理不同头和行。FP32 的可选宽度为 1、2、4、8、16、32。宽度变小可增加 CTA 数，也会增加矩阵重复读取。树形方案按相邻段分组，上扫并行形成组变换，树根对剩余组顺序扫描，下扫从各组的初态并行展开。最后一组没有后继，省去其出口摘要。支持一层或两层分组，要求 `P > radix ** depth`。

`gdn_scan/plans.py` 定义预设和六个整数字段，顺序为 `精度.根宽.上扫宽.下扫宽.分组大小.层数`。以 `3.2.264.232.4.1` 为例，每 4 段成一组。上、下扫各用 256 个生产线程，分别计算 64 行、32 行的状态块。共享内存双缓冲 M，`tcgen05.mma` 在 TMEM 中累加 FP32 矩阵乘积，读回后加偏置、更新状态。根部用 2 行 FP32 CTA 顺序推进。根部并行组少，窄行可增加 CTA，是否获益由校准决定。完整的跨段状态和跨层摘要都不常驻 TMEM。

| 字段 | 含义 |
| --- | --- |
| 精度 0 / 1 / 3 / 9 | FP32 / TF32 / BF16×3 / BF16×9 |
| 1–32 中的 2 的幂 | FP32 路径的行数 |
| 104 / 108 / 116 | warp MMA，取末两位为行数 |
| 216 / 232 / 264 | TMEM，256 个生产线程。BF16×9 不用 264 |
| 332 | TMEM，128 个生产线程，32 行 |
| 402 / 404 / 408 | 预打包 M 的 warp MMA 根部，2 / 4 / 8 行 |
| 上扫、下扫、分组、层数均为 0 | 串行 |

BF16×3 把每个操作数分成高位和残差两项，计算高高及两个交叉项。BF16×9 再分解一层残差，计算三项之间的全部九项。乘积用 FP32 累加。`bf16x3` 和 `bf16x9` 的默认树根走打包后的 warp MMA，`mixed` 和 `mixed9` 换成 FP32 根。预设只用于起步，历史每个形状用 `frozen.csv` 中的实际配置。

## 构建与工作区

```bash
export GDN_SCAN_LIB="$HOME/.cache/gdn_scan/local"
python -m gdn_scan.build --fp32-only
python -m gdn_scan.check --cuda --fp32-only
python -m gdn_scan.build --with-frost
```

`NVCC` 或 `--nvcc` 指定编译器。`CXX` 指定构建图适配层用的主机编译器。`--output` 可覆盖写入目录，运行时请将 `GDN_SCAN_LIB` 指向同一目录。在不同工作树、编译器或编译选项间切换时使用不同缓存目录。库中只生成 `sm_103a` 设备代码，没有其他芯片的回退路径。

`Plan.parse(tag).scratch_bytes(P,H,reverse=True)` 给出一次反向阶段调用的额外字节数，包括 FP32 转置、各层摘要和可选打包。它不计输入输出、自动微分保存值、cuDNN 工作区或图池。固定实验在同一流上复用各阶段的最大临时区。对大形状先估算内存，特别是保留多套图的整算子对照。
