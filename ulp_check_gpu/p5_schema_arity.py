# ============================================================
# 验证 5：测试脚本自身的 bug —— 返回值个数对不上
# ------------------------------------------------------------
# 现象：aten._batch_norm_with_update_functional 实际返回 6 个张量，
#       但用例里只解包了 5 个 → 是“测试脚本”写法问题，不是算子问题。
# 目的：打印 schema 即可确认，与设备无关（不需要 GPU/NPU）
# ============================================================
import torch


def main():
    schema = torch.ops.aten._batch_norm_with_update_functional.default._schema
    print("schema =", schema)
    print("返回值 = 6 个张量：")
    print("  out, save_mean, save_rstd, reserve, running_mean_out, running_var_out")
    print("若测试脚本只写 5 个接收变量 → 会报 unpack 错误（测试自身 bug）。")


if __name__ == "__main__":
    main()
