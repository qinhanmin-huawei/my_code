class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[5, 5, 5]", arg1_1: "b8[5, 5, 1]"):
        # File: /data/q00887602/test_from_community/Community-Use-Case-Testing/v2.13.0/inductor_npu/test_torchinductor_opinfo.py:1676 in fn, code: return func(*args, **kwargs)
        expand: "b8[5, 5, 5]" = torch.ops.aten.expand.default(arg1_1, [5, 5, 5]);  arg1_1 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        where: "f32[5, 5, 5]" = torch.ops.aten.where.self(expand, arg0_1, full_default);  full_default = None
        sum_2: "f32[1, 1, 1]" = torch.ops.aten.sum.dim_IntList(where, [0, 1, 2], True, dtype = torch.float32);  where = None
        sum_1: "i64[1, 1, 1]" = torch.ops.aten.sum.dim_IntList(expand, None, True)
        div: "f32[1, 1, 1]" = torch.ops.aten.div.Tensor(sum_2, sum_1);  sum_2 = None
        sub: "f32[5, 5, 5]" = torch.ops.aten.sub.Tensor(arg0_1, div);  arg0_1 = div = None
        mul: "f32[5, 5, 5]" = torch.ops.aten.mul.Tensor(sub, sub);  sub = None
        full_default_1: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        where_1: "f32[5, 5, 5]" = torch.ops.aten.where.self(expand, mul, full_default_1);  expand = mul = full_default_1 = None
        sum_3: "f32[]" = torch.ops.aten.sum.dim_IntList(where_1, [0, 1, 2], dtype = torch.float32);  where_1 = None
        view: "i64[]" = torch.ops.aten.reshape.default(sum_1, []);  sum_1 = None
        convert_element_type: "f32[]" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        sub_1: "f32[]" = torch.ops.aten.sub.Tensor(convert_element_type, 1.0);  convert_element_type = None
        full_default_2: "f32[]" = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        maximum: "f32[]" = torch.ops.aten.maximum.default(sub_1, full_default_2);  sub_1 = full_default_2 = None
        div_1: "f32[]" = torch.ops.aten.div.Tensor(sum_3, maximum);  sum_3 = maximum = None
        return (div_1,)
