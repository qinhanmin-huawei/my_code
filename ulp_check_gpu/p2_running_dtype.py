# ============================================================
# 验证 2：running stats 的 dtype 不一致
# ------------------------------------------------------------
# 现象：_native_batch_norm_legit_functional 在低精度(bf16/fp16)下，
#       eager 返回的 running_mean_out / running_var_out 是“输入 dtype”，
#       而“编译后(分解)”返回的是 float32 → 两者 dtype 不同。
# 返回：5 个值 = out, save_mean, save_rstd, running_mean_out, running_var_out
# 目的：看这个问题在 CUDA / NPU / CPU 上是否都存在
# ============================================================
import torch

# 【只改这一行】NPU 上改成 "npu"；没有 GPU 就改成 "cpu"
DEVICE = "cuda"
if DEVICE == "npu":
    import torch_npu  # noqa

NAMES = ["out", "save_mean", "save_rstd", "running_mean_out", "running_var_out"]


def bn_func(x, w, b, rm, rv):
    return torch.ops.aten._native_batch_norm_legit_functional(
        x, w, b, rm, rv, True, 0.1, 1e-5)


def main():
    shape = (4, 3, 5, 5)
    C = shape[1]
    dtype = torch.bfloat16              # 也可以改成 torch.float16
    x = torch.randn(shape, device=DEVICE, dtype=dtype)
    w = torch.ones(C, device=DEVICE, dtype=dtype)
    b = torch.zeros(C, device=DEVICE, dtype=dtype)
    rm = torch.zeros(C, device=DEVICE, dtype=dtype)
    rv = torch.ones(C, device=DEVICE, dtype=dtype)

    print("device =", DEVICE, " dtype =", dtype)

    eager = bn_func(x, w, b, rm, rv)
    comp = torch.compile(bn_func)(x, w, b, rm, rv)

    for i, name in enumerate(NAMES):
        d1 = eager[i].dtype                 # eager 的 dtype
        d2 = comp[i].dtype                  # 编译后的 dtype
        flag = "" if d1 == d2 else "   <== dtype 不一致!"
        print("  %-18s eager=%s  编译=%s%s" % (name, d1, d2, flag))


if __name__ == "__main__":
    main()
