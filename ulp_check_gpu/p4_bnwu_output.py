# ============================================================
# 验证 4：_batch_norm_with_update_functional 的“输出值”不一致
# ------------------------------------------------------------
# 现象：eager 与“编译后”的第 0 个输出(out)数值不同
#       （不是 dtype / shape 问题，是数值本身不一致）
# 返回：6 个值 = out, save_mean, save_rstd, reserve, rm_out, rv_out
# 目的：看这个问题在 CUDA / NPU / CPU 上是否都存在
# ============================================================
import torch

# 【只改这一行】NPU 上改成 "npu"；没有 GPU 就改成 "cpu"
DEVICE = "cuda"
if DEVICE == "npu":
    import torch_npu  # noqa


def bn_with_update(x, w, b, rm, rv):
    # 这个算子返回 6 个值，这里只取第 0 个 out
    out = torch.ops.aten._batch_norm_with_update_functional(
        x, w, b, rm, rv, 0.1, 1e-5)[0]
    return out


def main():
    shape = (4, 3, 8, 8)
    C = shape[1]
    dtype = torch.bfloat16
    x = torch.randn(shape, device=DEVICE, dtype=dtype) * 2000
    w = torch.randn(C, device=DEVICE, dtype=dtype) * 2000
    b = torch.randn(C, device=DEVICE, dtype=dtype) * 2000
    rm = torch.zeros(C, device=DEVICE, dtype=dtype)
    rv = torch.ones(C, device=DEVICE, dtype=dtype)

    eager = bn_with_update(x, w, b, rm, rv)
    comp = torch.compile(bn_with_update)(x, w, b, rm, rv)

    diff = (eager.float() - comp.float()).abs()
    ref = eager.float().abs()
    print("device =", DEVICE, " dtype =", dtype)
    print("  最大绝对差 = %.4f" % diff.max().item())
    print("  最大相对差 = %.5f" % (diff / ref.clamp_min(1e-30)).max().item())


if __name__ == "__main__":
    main()
