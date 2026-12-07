
import os
os.environ['TORCH_COMPILE_DEBUG'] = '1'
os.environ['TRITON_DISABLE_FFTS'] = '1'
os.environ['TORCH_COMPILE_DEBUG_DIR'] = '/data/q00887602/test_from_community/Community-Use-Case-Testing'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '1'
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/tmp/torchinductor_root'
os.environ['PYTORCH_TESTING_DEVICE_FOR_CUSTOM'] = 'privateuse1'
os.environ['PYTORCH_TESTING_DEVICE_EXCEPT_FOR'] = 'cuda,cpu'
os.environ['TRITON_CACHE_DIR'] = '/tmp/torchinductor_root/triton/0'
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'default'
os.environ.pop('TORCHDYNAMO_REPRO_AFTER', None)
os.environ.pop('TORCHDYNAMO_REPRO_LEVEL', None)

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
from math import inf
import torch._inductor.inductor_prims



import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config
torch._dynamo.config.suppress_errors = False
torch._dynamo.config.raise_on_ctx_manager_usage = True
torch._dynamo.config.raise_on_unsafe_aot_autograd = True
torch._dynamo.config.nested_graph_breaks = True
torch._dynamo.config.log_compilation_metrics = False
torch._inductor.config.fx_graph_cache = True
torch._inductor.config.post_grad_fusion_options = {'fav3_partition': {}}
torch._inductor.config.implicit_fallbacks = False
torch._inductor.config.loop_reindexing_after_fusion = False
torch._inductor.config.aten_distributed_optimizations.collective_estimator = 'benchmark'
torch._inductor.config.aten_distributed_optimizations.compute_estimator = 'benchmark'
torch._inductor.config.aten_distributed_optimizations.enable_fusion_regions = False
torch._inductor.config.aten_distributed_optimizations.pre_bucketing_fsdp_collectives = False
torch._inductor.config.shape_padding = False
torch._inductor.config.comprehensive_padding = False
torch._inductor.config.cpp.march = ''
torch._inductor.config.triton.coalesce_tiling_analysis = False
torch._inductor.config.triton.autotune_pointwise = False
torch._inductor.config.triton.mix_order_reduction = False
torch._inductor.config.test_configs.runtime_triton_dtype_assert = True
torch._inductor.config.test_configs.runtime_triton_shape_assert = True
torch._inductor.config.deterministic = False
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.triton.store_cubin = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.debug_partitioner = True
torch._functorch.config.enable_autograd_cache = True
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = True
torch._functorch.config.selective_decompose = False



isolate_fails_code_str = None





if "__compile_source__" in globals():
    import inspect as __after_aot_inspect
    import linecache as __after_aot_linecache
    __after_aot_filename = __after_aot_inspect.currentframe().f_code.co_filename
    __after_aot_linecache.cache[__after_aot_filename] = (
        len(__compile_source__),
        None,
        __compile_source__.splitlines(True),
        __after_aot_filename,
    )
# torch version: 2.13.0+cpu
# torch cuda version: None
# torch git version: cf30153c4c131c8164ee7798e5022d810682e2cb


# CUDA Info: 
# nvcc not found
# GPU Hardware Info: 
# Ascend950PR_9579 : 1 

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.reset_table()

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()



    def forward(self, arg0_1, arg1_1, arg2_1):
        full_default = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        minimum = torch.ops.aten.minimum.default(full_default, arg0_1);  full_default = None
        abs_1 = torch.ops.aten.abs.default(arg0_1)
        neg = torch.ops.aten.neg.default(abs_1);  abs_1 = None
        exp = torch.ops.aten.exp.default(neg);  neg = None
        log1p = torch.ops.aten.log1p.default(exp);  exp = None
        sub = torch.ops.aten.sub.Tensor(minimum, log1p);  minimum = log1p = None
        mul = torch.ops.aten.mul.Tensor(arg1_1, sub);  sub = None
        sub_1 = torch.ops.aten.sub.Tensor(1, arg1_1);  arg1_1 = None
        neg_1 = torch.ops.aten.neg.default(arg0_1);  arg0_1 = None
        full_default_1 = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        minimum_1 = torch.ops.aten.minimum.default(full_default_1, neg_1);  full_default_1 = None
        abs_2 = torch.ops.aten.abs.default(neg_1);  neg_1 = None
        neg_2 = torch.ops.aten.neg.default(abs_2);  abs_2 = None
        exp_1 = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        log1p_1 = torch.ops.aten.log1p.default(exp_1);  exp_1 = None
        sub_2 = torch.ops.aten.sub.Tensor(minimum_1, log1p_1);  minimum_1 = log1p_1 = None
        mul_1 = torch.ops.aten.mul.Tensor(sub_1, sub_2);  sub_1 = sub_2 = None
        add = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        neg_3 = torch.ops.aten.neg.default(add);  add = None
        mul_2 = torch.ops.aten.mul.Tensor(neg_3, arg2_1);  neg_3 = arg2_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_2, [1]);  mul_2 = None
        div = torch.ops.aten.div.Tensor(sum_1, 5);  sum_1 = None
        mean = torch.ops.aten.mean.default(div);  div = None
        return (mean,)

def load_args(reader):
    buf0 = reader.storage(None, 100, device=device(type='npu', index=0))
    reader.tensor(buf0, (5, 5), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 100, device=device(type='npu', index=0))
    reader.tensor(buf1, (5, 5), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 100, device=device(type='npu', index=0))
    reader.tensor(buf2, (5, 5), is_leaf=True)  # arg2_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)