"""An actual single-sequence GDN on CPU, including gradients for all six inputs."""

import torch
from gdn_scan.gdn import recurrent, sample, segmented


def main():
    # 23 tokens and span 4 give six pieces with a short tail. Hqk/Hv = 1/2.
    inputs = sample()
    y, final = segmented(*inputs, span=4, plan="tree")
    loss = y.square().sum() + final.square().sum()
    grads = torch.autograd.grad(loss, inputs)
    ref, ref_final = recurrent(*inputs)
    ref_grads = torch.autograd.grad(ref.square().sum() + ref_final.square().sum(), inputs)
    for x, expected in zip((y, final, *grads), (ref, ref_final, *ref_grads), strict=True):
        torch.testing.assert_close(x, expected, rtol=1e-11, atol=1e-11)
    print(
        f"O {tuple(y.shape)}, HT {tuple(final.shape)}, {len(grads)} gradients agree with the direct recurrence"
    )


if __name__ == "__main__":
    main()
