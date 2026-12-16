# ============================================================
# 验证 3：ULP / 固定容差“误判”问题
# ------------------------------------------------------------
# 现象：大数值输入(randn*2000) + 低精度(bf16)时，
#       eager 与“编译后”输出的差异按“固定 rtol”判定会失败，
#       但其实差异只有几个 ULP（最小刻度级）。
# 目的：看这个问题在 CUDA / NPU / CPU 上是否都存在
# ============================================================
import torch

# 【只改这一行】NPU 上改成 "npu"；没有 GPU 就改成 "cpu"
DEVICE = "cuda"
if DEVICE == "npu":
    import torch_npu  # noqa

# 每个 dtype 的尾数位数（torch.finfo 没有 nmant，这里手写）
NMANT = {torch.bfloat16: 7, torch.float16: 10, torch.float32: 23}


def bn_legit(x, w, b, rm, rv):
    out, _, _ = torch.ops.aten._native_batch_norm_legit(
        x, w, b, rm, rv, True, 0.1, 1e-5)
    return out


def one_ulp(x, dtype):
    # 当前数量级下的 1 个 ULP = 2^( floor(log2|x|) - 尾数位数 )
    e = torch.floor(torch.log2(x.abs().clamp_min(1e-30)))
    return torch.pow(2.0, e - NMANT[dtype])


def main():
    shape = (4, 3, 8, 8)
    C = shape[1]
    dtype = torch.bfloat16
    # 关键：输入用大数值（和测试里一样 randn*2000）
    x = torch.randn(shape, device=DEVICE, dtype=dtype) * 2000
    w = torch.randn(C, device=DEVICE, dtype=dtype) * 2000
    b = torch.randn(C, device=DEVICE, dtype=dtype) * 2000
    rm = torch.zeros(C, device=DEVICE, dtype=dtype)
    rv = torch.ones(C, device=DEVICE, dtype=dtype)

    eager = bn_legit(x, w, b, rm, rv)
    comp = torch.compile(bn_legit)(x, w, b, rm, rv)

    diff = (eager.float() - comp.float()).abs()
    ref = eager.float().abs()
    max_abs = diff.max().item()                                   # 最大绝对差
    max_rel = (diff / ref.clamp_min(1e-30)).max().item()           # 最大相对差
    max_ulp = (diff / one_ulp(eager, dtype)).max().item()         # 差了几个 ULP

    rtol = 5e-3            # 测试对 bf16 用的固定容差
    print("device =", DEVICE, " dtype =", dtype)
    print("  最大绝对差      = %.4f" % max_abs)
    print("  最大相对差      = %.5f" % max_rel)
    print("  折合 ULP 个数   = %.2f" % max_ulp)
    print("  固定 rtol(bf16) = %.3f  ->  %s"
          % (rtol, "超容差(判失败)" if max_rel > rtol else "在容差内(通过)"))


if __name__ == "__main__":
    main()
