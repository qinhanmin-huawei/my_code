# AOT ID: ['14_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch_npu._C import _npu_getCurrentRawStreamNoWait as get_raw_stream
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch_npu._C import _npu_getCurrentRawStreamNoWait as get_raw_stream
import torch_npu
torch_npu.npu._initialized = torch_npu.npu.is_initialized()
has_initialized = False
import torch_npu._inductor.runtime.triton_heuristics as triton_heuristics

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p
import torch_npu
empty_strided_npu = torch_npu._C._empty_strided_npu


# kernel path: /tmp/torchinductor_root/hh/chhz4xucspvykaxnom32wpqsz427qtupedk23husncgbzahogfjy.py
# Topologically Sorted Source Nodes: [var], Original ATen: [aten.sum, aten.ones, aten.div, aten.sub, aten.mul, aten.view, aten._to_copy, aten.new_zeros, aten.maximum]
# Source node to ATen node mapping:
#   var => convert_element_type, div, div_1, full_default, full_default_1, maximum, mul, sub, sub_1, sum_1, sum_2, sum_3, view
# Graph fragment:
#   %arg0_1 : Tensor "f32[5, 5, 5][25, 5, 1]npu:0" = PlaceHolder[target=arg0_1]
#   %sum_2 : Tensor "f32[5, 1, 5][5, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%arg0_1, [1], True), kwargs = {dtype: torch.float32})
#   %full_default : Tensor "i64[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([5, 5, 5], 1), kwargs = {dtype: torch.int64, layout: torch.strided, device: npu:0, pin_memory: False})
#   %sum_1 : Tensor "i64[5, 1, 5][5, 5, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%full_default, [1], True), kwargs = {dtype: torch.int64})
#   %div : Tensor "f32[5, 1, 5][5, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_2, %sum_1), kwargs = {})
#   %sub : Tensor "f32[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %div), kwargs = {})
#   %mul : Tensor "f32[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %sub), kwargs = {})
#   %sum_3 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul, [1]), kwargs = {dtype: torch.float32})
#   %view : Tensor "i64[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_1, [5, 5]), kwargs = {})
#   %convert_element_type : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, 1.0), kwargs = {})
#   %full_default_1 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %maximum : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%sub_1, %full_default_1), kwargs = {})
#   %div_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_3, %maximum), kwargs = {})
#   return %div_1
# SchedulerNodes: [SchedulerNode(name='op0')]

triton_poi_fused__to_copy_div_maximum_mul_new_z_0 = async_compile.triton('triton_poi_fused__to_copy_div_maximum_mul_new_z_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

import torch
import torch_npu
if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
    torch_npu.npu._initialized = True
from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
from torch_npu._inductor.runtime import triton_helpers
from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math

@triton_heuristics.pointwise(
    size_hints={'y0': 5, 'x1': 5}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'y0_numel': 'i32', 'x1_numel': 'i32', 'Y0BLOCK': 'i32', 'X1BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_div_maximum_mul_new_z_0', 'mutated_arg_names': [], 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'split_axis': [0, 1], 'tiling_axis': [0, 1], 'no_loop_axis': [], 'axis_names': ['y0', 'x1'], 'axis_static_values': (('y0', 5), ('x1', 5)), 'low_dims': {1}, 'num_load': 5, 'num_store': 0, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('Y0BLOCK', 'X1BLOCK'), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_div_maximum_mul_new_z_0(in_ptr0, out_ptr0, y0_numel, x1_numel, Y0BLOCK, X1BLOCK, Y0BLOCK_SUB : tl.constexpr, X1BLOCK_SUB : tl.constexpr):
    y0_offset = tl.program_id(0) * Y0BLOCK
    base_y0= tl.arange(0, Y0BLOCK_SUB)
    loops_y0 = (Y0BLOCK + Y0BLOCK_SUB - 1) // Y0BLOCK_SUB
    x1_offset = tl.program_id(1) * X1BLOCK
    base_x1= tl.arange(0, X1BLOCK_SUB)
    loops_x1 = (X1BLOCK + X1BLOCK_SUB - 1) // X1BLOCK_SUB
    for loop_y0 in range(loops_y0):
        y0 = y0_offset + (loop_y0 * Y0BLOCK_SUB) + base_y0[:,None]
        y0_mask = y0 < min(Y0BLOCK+y0_offset, y0_numel)
        for loop_x1 in range(loops_x1):
            x1 = x1_offset + (loop_x1 * X1BLOCK_SUB) + base_x1[None,:]
            x1_mask = x1 < min(X1BLOCK+x1_offset, x1_numel)
            tmp0 = tl.load(in_ptr0 + (x1 + 25*y0), x1_mask & y0_mask)
            tl.static_assert(tmp0.dtype == tl.float32)
            tmp1 = tl.load(in_ptr0 + (5 + x1 + 25*y0), x1_mask & y0_mask)
            tl.static_assert(tmp1.dtype == tl.float32)
            tmp3 = tl.load(in_ptr0 + (10 + x1 + 25*y0), x1_mask & y0_mask)
            tl.static_assert(tmp3.dtype == tl.float32)
            tmp5 = tl.load(in_ptr0 + (15 + x1 + 25*y0), x1_mask & y0_mask)
            tl.static_assert(tmp5.dtype == tl.float32)
            tmp7 = tl.load(in_ptr0 + (20 + x1 + 25*y0), x1_mask & y0_mask)
            tl.static_assert(tmp7.dtype == tl.float32)
            tmp2 = tmp0 + tmp1
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tmp4 = tmp2 + tmp3
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tmp6 = tmp4 + tmp5
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tmp8 = tmp6 + tmp7
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tmp9 = tl.full([1, 1], 5.0, tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tmp10 = (tmp8 / tmp9)
            tl.static_assert(tmp10.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tmp11 = tmp0 - tmp10
            tl.static_assert(tmp11.dtype == tl.float32)
            tl.static_assert(tmp11.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tl.static_assert(tmp11.dtype == tl.float32)
            tmp12 = tmp11 * tmp11
            tl.static_assert(tmp12.dtype == tl.float32)
            tl.static_assert(tmp12.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tmp13 = tmp1 - tmp10
            tl.static_assert(tmp13.dtype == tl.float32)
            tl.static_assert(tmp13.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tl.static_assert(tmp13.dtype == tl.float32)
            tmp14 = tmp13 * tmp13
            tl.static_assert(tmp14.dtype == tl.float32)
            tl.static_assert(tmp14.dtype == tl.float32)
            tmp15 = tmp12 + tmp14
            tl.static_assert(tmp15.dtype == tl.float32)
            tl.static_assert(tmp15.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tmp16 = tmp3 - tmp10
            tl.static_assert(tmp16.dtype == tl.float32)
            tl.static_assert(tmp16.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tl.static_assert(tmp16.dtype == tl.float32)
            tmp17 = tmp16 * tmp16
            tl.static_assert(tmp17.dtype == tl.float32)
            tl.static_assert(tmp17.dtype == tl.float32)
            tmp18 = tmp15 + tmp17
            tl.static_assert(tmp18.dtype == tl.float32)
            tl.static_assert(tmp18.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tmp19 = tmp5 - tmp10
            tl.static_assert(tmp19.dtype == tl.float32)
            tl.static_assert(tmp19.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tl.static_assert(tmp19.dtype == tl.float32)
            tmp20 = tmp19 * tmp19
            tl.static_assert(tmp20.dtype == tl.float32)
            tl.static_assert(tmp20.dtype == tl.float32)
            tmp21 = tmp18 + tmp20
            tl.static_assert(tmp21.dtype == tl.float32)
            tl.static_assert(tmp21.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tmp22 = tmp7 - tmp10
            tl.static_assert(tmp22.dtype == tl.float32)
            tl.static_assert(tmp22.dtype == tl.float32)
            tl.static_assert(tmp2.dtype == tl.float32)
            tl.static_assert(tmp4.dtype == tl.float32)
            tl.static_assert(tmp6.dtype == tl.float32)
            tl.static_assert(tmp8.dtype == tl.float32)
            tl.static_assert(tmp9.dtype == tl.float32)
            tl.static_assert(tmp10.dtype == tl.float32)
            tl.static_assert(tmp22.dtype == tl.float32)
            tmp23 = tmp22 * tmp22
            tl.static_assert(tmp23.dtype == tl.float32)
            tl.static_assert(tmp23.dtype == tl.float32)
            tmp24 = tmp21 + tmp23
            tl.static_assert(tmp24.dtype == tl.float32)
            tl.static_assert(tmp24.dtype == tl.float32)
            tmp25 = tl.full([1, 1], 4.0, tl.float32)
            tl.static_assert(tmp25.dtype == tl.float32)
            tl.static_assert(tmp25.dtype == tl.float32)
            tmp26 = (tmp24 / tmp25)
            tl.static_assert(tmp26.dtype == tl.float32)
            tl.static_assert(tmp26.dtype == tl.float32)
            tl.store(out_ptr0 + (x1 + 5*y0), tmp26, x1_mask & y0_mask)
''', device_str='npu')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, = args
        args.clear()
        with torch.npu.utils.device(0):
            torch.npu.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf0 = empty_strided_npu((5, 5), (5, 1), torch.float32)
            # Topologically Sorted Source Nodes: [var], Original ATen: [aten.sum, aten.ones, aten.div, aten.sub, aten.mul, aten.view, aten._to_copy, aten.new_zeros, aten.maximum]
            # [Provenance debug handles] triton_poi_fused__to_copy_div_maximum_mul_new_z_0:1
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_div_maximum_mul_new_z_0.run(arg0_1, buf0, 5, 5, stream=raw_stream0)
            del arg0_1
        return (buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((5, 5, 5), (25, 5, 1), device='npu:0', dtype=torch.float32)
    return [arg0_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='npu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
