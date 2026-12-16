# ============================================================
# 验证 1：batch_norm 分解的“除零”问题
# ------------------------------------------------------------
# 现象：_native_batch_norm_legit 在“每个通道只有 1 个元素”时，
#       分解里用 n/(n-1) 求方差，n = 1 → 除以 0 报错。
# 触发条件：input.numel() == 通道数 C   （即每个通道恰好 1 个数）
# 目的：看这个问题在 CUDA / NPU / CPU 上是否都存在
# ============================================================
import torch

# 【只改这一行】NPU 上改成 "npu"；没有 GPU 就改成 "cpu"
DEVICE = "cuda"
if DEVICE == "npu":
    import torch_npu  # noqa


def bn_legit(x, w, b, rm, rv):
    # 直接调用底层算子：training=True 且给了 running_mean / running_var
    # 返回 3 个值：out, save_mean, save_rstd
    out, save_mean, save_rstd = torch.ops.aten._native_batch_norm_legit(
        x, w, b, rm, rv, True, 0.1, 1e-5)
    return out


def main():
    shape = (1, 4, 1, 1)                 # numel=4, C=4 → 每个通道 1 个元素
    C = shape[1]
    x = torch.randn(shape, device=DEVICE)
    w = torch.ones(C, device=DEVICE)
    b = torch.zeros(C, device=DEVICE)
    rm = torch.zeros(C, device=DEVICE)
    rv = torch.ones(C, device=DEVICE)

    print("device =", DEVICE, " shape =", shape)

    # 1) 不编译（eager），一般正常
    out = bn_legit(x, w, b, rm, rv)
    print("  [eager] 正常，输出 shape =", tuple(out.shape))

    # 2) 编译（inductor）：会走分解，可能触发除零
    try:
        torch.compile(bn_legit)(x, w, b, rm, rv)
        print("  [inductor] 正常，未触发除零")
    except Exception as e:
        print("  [inductor] 报错 →", type(e).__name__, ":", str(e)[:180])

    # 3) aot_eager：强制走 ATen 分解，更容易触发
    try:
        torch.compile(bn_legit, backend="aot_eager")(x, w, b, rm, rv)
        print("  [aot_eager] 正常，未触发除零")
    except Exception as e:
        print("  [aot_eager] 报错 →", type(e).__name__, ":", str(e)[:180])


if __name__ == "__main__":
    main()
