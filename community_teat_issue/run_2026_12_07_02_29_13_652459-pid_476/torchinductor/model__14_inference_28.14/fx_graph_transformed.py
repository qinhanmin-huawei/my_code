class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[5, 5, 5]"):
        # File: /data/q00887602/test_from_community/Community-Use-Case-Testing/v2.13.0/inductor_npu/test_torchinductor_opinfo.py:1676 in fn, code: return func(*args, **kwargs)
        sum_2: "f32[5, 1, 5]" = torch.ops.aten.sum.dim_IntList(arg0_1, [1], True, dtype = torch.float32)
        full_default: "i64[5, 5, 5]" = torch.ops.aten.full.default([5, 5, 5], 1, dtype = torch.int64, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        sum_1: "i64[5, 1, 5]" = torch.ops.aten.sum.dim_IntList(full_default, [1], True, dtype = torch.int64);  full_default = None
        div: "f32[5, 1, 5]" = torch.ops.aten.div.Tensor(sum_2, sum_1);  sum_2 = None
        sub: "f32[5, 5, 5]" = torch.ops.aten.sub.Tensor(arg0_1, div);  arg0_1 = div = None
        mul: "f32[5, 5, 5]" = torch.ops.aten.mul.Tensor(sub, sub);  sub = None
        sum_3: "f32[5, 5]" = torch.ops.aten.sum.dim_IntList(mul, [1], dtype = torch.float32);  mul = None
        view: "i64[5, 5]" = torch.ops.aten.reshape.default(sum_1, [5, 5]);  sum_1 = None
        convert_element_type: "f32[5, 5]" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        sub_1: "f32[5, 5]" = torch.ops.aten.sub.Tensor(convert_element_type, 1.0);  convert_element_type = None
        full_default_1: "f32[]" = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        maximum: "f32[5, 5]" = torch.ops.aten.maximum.default(sub_1, full_default_1);  sub_1 = full_default_1 = None
        div_1: "f32[5, 5]" = torch.ops.aten.div.Tensor(sum_3, maximum);  sum_3 = maximum = None
        return (div_1,)
