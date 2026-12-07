class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[5, 5]", arg1_1: "f32[5, 5]", arg2_1: "f32[5, 5]"):
        # File: /data/q00887602/test_from_community/Community-Use-Case-Testing/v2.13.0/inductor_npu/test_torchinductor_opinfo.py:1676 in fn, code: return func(*args, **kwargs)
        full_default: "f32[]" = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        minimum: "f32[5, 5]" = torch.ops.aten.minimum.default(full_default, arg0_1);  full_default = None
        abs_1: "f32[5, 5]" = torch.ops.aten.abs.default(arg0_1)
        neg: "f32[5, 5]" = torch.ops.aten.neg.default(abs_1);  abs_1 = None
        exp: "f32[5, 5]" = torch.ops.aten.exp.default(neg);  neg = None
        log1p: "f32[5, 5]" = torch.ops.aten.log1p.default(exp);  exp = None
        sub: "f32[5, 5]" = torch.ops.aten.sub.Tensor(minimum, log1p);  minimum = log1p = None
        mul: "f32[5, 5]" = torch.ops.aten.mul.Tensor(arg1_1, sub);  sub = None
        sub_1: "f32[5, 5]" = torch.ops.aten.sub.Tensor(1, arg1_1);  arg1_1 = None
        neg_1: "f32[5, 5]" = torch.ops.aten.neg.default(arg0_1);  arg0_1 = None
        full_default_1: "f32[]" = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        minimum_1: "f32[5, 5]" = torch.ops.aten.minimum.default(full_default_1, neg_1);  full_default_1 = None
        abs_2: "f32[5, 5]" = torch.ops.aten.abs.default(neg_1);  neg_1 = None
        neg_2: "f32[5, 5]" = torch.ops.aten.neg.default(abs_2);  abs_2 = None
        exp_1: "f32[5, 5]" = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        log1p_1: "f32[5, 5]" = torch.ops.aten.log1p.default(exp_1);  exp_1 = None
        sub_2: "f32[5, 5]" = torch.ops.aten.sub.Tensor(minimum_1, log1p_1);  minimum_1 = log1p_1 = None
        mul_1: "f32[5, 5]" = torch.ops.aten.mul.Tensor(sub_1, sub_2);  sub_1 = sub_2 = None
        add: "f32[5, 5]" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        neg_3: "f32[5, 5]" = torch.ops.aten.neg.default(add);  add = None
        mul_2: "f32[5, 5]" = torch.ops.aten.mul.Tensor(neg_3, arg2_1);  neg_3 = arg2_1 = None
        sum_1: "f32[5]" = torch.ops.aten.sum.dim_IntList(mul_2, [1]);  mul_2 = None
        div: "f32[5]" = torch.ops.aten.div.Tensor(sum_1, 5);  sum_1 = None
        mean: "f32[]" = torch.ops.aten.mean.default(div);  div = None
        return (mean,)
