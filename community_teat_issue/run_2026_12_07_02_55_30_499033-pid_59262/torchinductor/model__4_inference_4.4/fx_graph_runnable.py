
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
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.deterministic = False
torch._inductor.config.triton.store_cubin = False
torch._inductor.config.triton.cudagraphs = False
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
        self.register_buffer('_tensor_constant0', tensor(0, device='npu:0', dtype=torch.int32).to("npu:0"))
        self.register_buffer('_tensor_constant1', tensor(0., device='npu:0').to("npu:0"))



    def forward(self, arg0_1, arg1_1):
        expand = torch.ops.aten.expand.default(arg1_1, [5, 5, 5]);  arg1_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(expand, None, True)
        full_default = torch.ops.aten.full.default([], 0, dtype = torch.int32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand, arg0_1, full_default);  full_default = None
        sum_2 = torch.ops.aten.sum.dim_IntList(where, [0, 1, 2], True, dtype = torch.float32);  where = None
        div = torch.ops.aten.div.Tensor(sum_2, sum_1);  sum_2 = None
        sub = torch.ops.aten.sub.Tensor(arg0_1, div);  arg0_1 = div = None
        mul = torch.ops.aten.mul.Tensor(sub, sub);  sub = None
        full_default_1 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        where_1 = torch.ops.aten.where.self(expand, mul, full_default_1);  expand = mul = full_default_1 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(where_1, [0, 1, 2], dtype = torch.float32);  where_1 = None
        view = torch.ops.aten.view.default(sum_1, []);  sum_1 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        sub_1 = torch.ops.aten.sub.Tensor(convert_element_type, 1.0);  convert_element_type = None
        full_default_2 = torch.ops.aten.full.default([], 0, dtype = torch.float32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        maximum = torch.ops.aten.maximum.default(sub_1, full_default_2);  sub_1 = full_default_2 = None
        div_1 = torch.ops.aten.div.Tensor(sum_3, maximum);  sum_3 = maximum = None
        return (div_1,)

def load_args(reader):
    buf0 = reader.storage(None, 500, device=device(type='npu', index=0), dtype_hint=torch.int32)
    reader.tensor(buf0, (5, 5, 5), dtype=torch.int32, is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 25, device=device(type='npu', index=0), dtype_hint=torch.bool)
    reader.tensor(buf1, (5, 5, 1), dtype=torch.bool, is_leaf=True)  # arg1_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)