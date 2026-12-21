# cuDNN 对照和可选图适配

独立扫描的构建和数值检查无需安装 cuDNN Frontend、CUTLASS DSL、Flash Linear Attention 或第三方 KDA 内核。下面的环境仅用于整算子对照。请使用单独的虚拟环境和用户自行获取的依赖。

## 实验环境

历史记录为 Linux x86-64、CPython 3.12、PyTorch 2.13.0+cu130、CUDA 13.0（NVCC 13.0.88）、cuDNN 后端 9.20.0、CUTLASS DSL 4.9.0，设备计算能力 10.3、148 个 SM。以这些字段限定实验范围。历史环境的 Frontend Python 源码自报 1.36.0，编译扩展来自 1.35.1 wheel。这一组合需要单独准备，不能仅按 Python 版本字符串判断。

下列命令假设已具备兼容的 CUDA 版 PyTorch、驱动和可被动态加载的 cuDNN 后端。请在独立虚拟环境执行，保留下载包的许可文件。这里固定 [NVIDIA/cudnn-frontend 的版本](https://github.com/NVIDIA/cudnn-frontend/tree/c77075bc5e7b239fedf8848aa263c5cb738beab4)。如只做 `public` 试验，也可自行验证提供三个公开接口的等效版本。

```bash
set -eu
FE_DIR=$(mktemp -d)
export FE_DIR
FE_REV=c77075bc5e7b239fedf8848aa263c5cb738beab4
curl -fL "https://codeload.github.com/NVIDIA/cudnn-frontend/tar.gz/$FE_REV" -o "$FE_DIR/fe.tgz"
echo "69e90128881e754687db2f4823f7b0e3719f03a086183ec8d59a8a6c6e69aa32  $FE_DIR/fe.tgz" | sha256sum -c -
tar -xzf "$FE_DIR/fe.tgz" -C "$FE_DIR"
FE_SRC="$FE_DIR/cudnn-frontend-$FE_REV"
python -m pip download --only-binary=:all: --no-deps -d "$FE_DIR" nvidia-cudnn-frontend==1.35.1
WHEEL=$(find "$FE_DIR" -maxdepth 1 -name 'nvidia_cudnn_frontend-1.35.1-cp312-*.whl')
echo "77087c5d4a61f4a2003b754bd4a6d5033ae817dfa3affb07300a562940b2e219  $WHEEL" | sha256sum -c -
python -m pip install "$WHEEL" 'nvidia-cutlass-dsl[cu13]==4.9.0'
EXT=$(python -c 'from importlib.metadata import distribution as d; print(d("nvidia-cudnn-frontend").locate_file("cudnn/_compiled_module.cpython-312-x86_64-linux-gnu.so"))')
ln -s "$EXT" "$FE_SRC/python/cudnn/"
python tools/verify_frontend.py "$FE_DIR/fe.tgz" "$FE_SRC"
export PYTHONPATH="$FE_SRC/python${PYTHONPATH:+:$PYTHONPATH}"
export CUDNN_FRONTEND_CPP_LAUNCHER=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m gdn_scan.build --with-frost
```

设置 `PYTHONPATH` 和开关后再启动新的 Python 进程。唯一额外文件是外部工作目录下指向 wheel 扩展的符号链接，无需修改上游源码。`tools/verify_frontend.py` 只读比对归档、包文件和扩展摘要，无需访问 CUDA。它在本次整理时核对了 3,899 个归档文件。SHA 不匹配时请检查平台和包版本。不要把扩展、源码归档或解压目录放入本仓库。

## 公开接口

`gdn_scan.frontend.baseline` 调用一次 `gated_delta_net`。`piecewise` 调用 `gated_delta_net_summary` 获取每段的 H 和 M，用本仓库内核计算入口状态，再把各段作为独立序列调用 GDN。反向通过 `gated_delta_net_summary_bwd` 构造输出梯度的贡献，反序传播末态梯度，最后运行每段 GDN 的反向。它不依赖 Frontend 私有成员。

```python
import torch
from gdn_scan.frontend import piecewise
from gdn_scan.gdn import sample

args = sample(8192, 2, 2, 128, device="cuda", dtype=torch.float32, model_dtypes=True)
y, ht = piecewise(*args, span=512, plan="mixed")
grads = torch.autograd.grad((y, ht), args, (torch.ones_like(y), torch.ones_like(ht)))
```

传入 BF16 的 Q、K、V 和 beta，FP32 的 log 门及初态。段长取 64 的正倍数。`python -m gdn_scan.check --cuda --frontend` 用 384 个 token 的独立 FP64 直接递推核对公开入口的输出、末态和六个梯度。短例的通过阈值属于排错设置，不能作为长序列精度承诺。

## 历史图替换

`--engine graph` 限单进程内专用线程、单个非默认流、单序列、148 SM。运行时依赖 PyTorch 的 `CUDAGraph(keep_graph=True)`、`raw_cuda_graph()` 和 CUDA Driver API。预热期间临时设置 Frontend 的分段选择、缓存和工作区分配钩子，退出作用域后恢复。捕获期间不要并发使用同一进程中的 cuDNN。

基线原图不变。在克隆图中按依赖顺序找到 `frost_state_chain`，用扫描子图替换。F 有一个位置，F+B 有前向、重算和反向三个位置。图适配器校验关键 Python 文件与扩展、引擎、状态布局、切分、节点数和依赖顺序。上游内部接口、节点名称或布局变化可能使适配器失效，失败时不会自动换到另一种实现。`graph.cc` 只在 `--with-frost` 时编译。运行时由驱动提供 `libcuda.so.1`。

`public` 对分段摘要、边界构造、接口调用和整段重放一起计时。`graph` 保持原图的段内算子，允许独立调节段数。两种路径都要先在目标机器上做数值检查。图替换属于研究复测接口，不宜直接嵌入并发服务。
