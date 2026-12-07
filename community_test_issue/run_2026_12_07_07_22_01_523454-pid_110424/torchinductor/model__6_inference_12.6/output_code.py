# AOT ID: ['6_inference']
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


# kernel path: /tmp/torchinductor_root/3i/c3ixnfqhzd6243wk476l3nlapmvi74qw362dnh3rkmws4coa6elc.py
# Topologically Sorted Source Nodes: [multilabel_soft_margin_loss], Original ATen: [aten.log_sigmoid_forward, aten.mul, aten.rsub, aten.neg, aten.add, aten.sum]
# Source node to ATen node mapping:
#   multilabel_soft_margin_loss => abs_1, abs_2, add, exp, exp_1, full_default, full_default_1, log1p, log1p_1, minimum, minimum_1, mul, mul_1, mul_2, neg, neg_1, neg_2, neg_3, sub, sub_1, sub_2, sum_1
# Graph fragment:
#   %arg1_1 : Tensor "f32[5, 5][5, 1]npu:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f32[5, 5][5, 1]npu:0" = PlaceHolder[target=arg0_1]
#   %arg2_1 : Tensor "f32[5, 5][5, 1]npu:0" = PlaceHolder[target=arg2_1]
#   %full_default : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %minimum : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%full_default, %arg0_1), kwargs = {})
#   %abs_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%arg0_1,), kwargs = {})
#   %neg : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%abs_1,), kwargs = {})
#   %exp : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg,), kwargs = {})
#   %log1p : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp,), kwargs = {})
#   %sub : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%minimum, %log1p), kwargs = {})
#   %mul : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %sub), kwargs = {})
#   %sub_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg1_1), kwargs = {})
#   %full_default_1 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %neg_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%arg0_1,), kwargs = {})
#   %minimum_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%full_default_1, %neg_1), kwargs = {})
#   %abs_2 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%neg_1,), kwargs = {})
#   %neg_2 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%abs_2,), kwargs = {})
#   %exp_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %log1p_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_1,), kwargs = {})
#   %sub_2 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%minimum_1, %log1p_1), kwargs = {})
#   %mul_1 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %sub_2), kwargs = {})
#   %add : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul, %mul_1), kwargs = {})
#   %neg_3 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add,), kwargs = {})
#   %mul_2 : Tensor "f32[5, 5][5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_3, %arg2_1), kwargs = {})
#   %sum_1 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_2, [1]), kwargs = {})
#   return %sum_1
# SchedulerNodes: [SchedulerNode(name='op0')]

triton_poi_fused_add_log_sigmoid_forward_mul_ne_0 = async_compile.triton('triton_poi_fused_add_log_sigmoid_forward_mul_ne_0', '''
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
    size_hints={'x0': 5}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'x0_numel': 'i32', 'X0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_log_sigmoid_forward_mul_ne_0', 'mutated_arg_names': [], 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'split_axis': [0], 'tiling_axis': [0], 'no_loop_axis': [], 'axis_names': ['x0'], 'axis_static_values': (('x0', 5),), 'low_dims': {0}, 'num_load': 15, 'num_store': 0, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('X0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_log_sigmoid_forward_mul_ne_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, x0_numel, X0BLOCK, X0BLOCK_SUB : tl.constexpr):
    x0_offset = tl.program_id(0) * X0BLOCK
    base_x0= tl.arange(0, X0BLOCK_SUB)
    loops_x0 = (X0BLOCK + X0BLOCK_SUB - 1) // X0BLOCK_SUB
    for loop_x0 in range(loops_x0):
        x0 = x0_offset + (loop_x0 * X0BLOCK_SUB) + base_x0
        x0_mask = x0 < min(X0BLOCK+x0_offset, x0_numel)
        tmp0 = tl.load(in_ptr0 + (5*x0), x0_mask)
        tl.static_assert(tmp0.dtype == tl.float32)
        tmp1 = tl.load(in_ptr1 + (5*x0), x0_mask)
        tl.static_assert(tmp1.dtype == tl.float32)
        tmp22 = tl.load(in_ptr2 + (5*x0), x0_mask)
        tl.static_assert(tmp22.dtype == tl.float32)
        tmp24 = tl.load(in_ptr0 + (1 + 5*x0), x0_mask)
        tl.static_assert(tmp24.dtype == tl.float32)
        tmp25 = tl.load(in_ptr1 + (1 + 5*x0), x0_mask)
        tl.static_assert(tmp25.dtype == tl.float32)
        tmp44 = tl.load(in_ptr2 + (1 + 5*x0), x0_mask)
        tl.static_assert(tmp44.dtype == tl.float32)
        tmp47 = tl.load(in_ptr0 + (2 + 5*x0), x0_mask)
        tl.static_assert(tmp47.dtype == tl.float32)
        tmp48 = tl.load(in_ptr1 + (2 + 5*x0), x0_mask)
        tl.static_assert(tmp48.dtype == tl.float32)
        tmp67 = tl.load(in_ptr2 + (2 + 5*x0), x0_mask)
        tl.static_assert(tmp67.dtype == tl.float32)
        tmp70 = tl.load(in_ptr0 + (3 + 5*x0), x0_mask)
        tl.static_assert(tmp70.dtype == tl.float32)
        tmp71 = tl.load(in_ptr1 + (3 + 5*x0), x0_mask)
        tl.static_assert(tmp71.dtype == tl.float32)
        tmp90 = tl.load(in_ptr2 + (3 + 5*x0), x0_mask)
        tl.static_assert(tmp90.dtype == tl.float32)
        tmp93 = tl.load(in_ptr0 + (4 + 5*x0), x0_mask)
        tl.static_assert(tmp93.dtype == tl.float32)
        tmp94 = tl.load(in_ptr1 + (4 + 5*x0), x0_mask)
        tl.static_assert(tmp94.dtype == tl.float32)
        tmp113 = tl.load(in_ptr2 + (4 + 5*x0), x0_mask)
        tl.static_assert(tmp113.dtype == tl.float32)
        tmp2 = tl.full([1], 0.0, tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp3 = triton_helpers.minimum(tmp2, tmp1)
        tl.static_assert(tmp3.dtype == tl.float32)
        tl.static_assert(tmp3.dtype == tl.float32)
        tmp4 = tl_math.abs(tmp1)
        tl.static_assert(tmp4.dtype == tl.float32)
        tl.static_assert(tmp4.dtype == tl.float32)
        tmp5 = -tmp4
        tl.static_assert(tmp5.dtype == tl.float32)
        tl.static_assert(tmp5.dtype == tl.float32)
        tmp6 = libdevice.exp(tmp5)
        tl.static_assert(tmp6.dtype == tl.float32)
        tl.static_assert(tmp6.dtype == tl.float32)
        tmp7 = libdevice.log1p(tmp6)
        tl.static_assert(tmp7.dtype == tl.float32)
        tl.static_assert(tmp7.dtype == tl.float32)
        tmp8 = tmp3 - tmp7
        tl.static_assert(tmp8.dtype == tl.float32)
        tl.static_assert(tmp8.dtype == tl.float32)
        tmp9 = tmp0 * tmp8
        tl.static_assert(tmp9.dtype == tl.float32)
        tl.static_assert(tmp9.dtype == tl.float32)
        tmp10 = tl.full([1], 1.0, tl.float32)
        tl.static_assert(tmp10.dtype == tl.float32)
        tl.static_assert(tmp10.dtype == tl.float32)
        tmp11 = tmp10 - tmp0
        tl.static_assert(tmp11.dtype == tl.float32)
        tl.static_assert(tmp11.dtype == tl.float32)
        tmp12 = -tmp1
        tl.static_assert(tmp12.dtype == tl.float32)
        tl.static_assert(tmp12.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp13 = triton_helpers.minimum(tmp2, tmp12)
        tl.static_assert(tmp13.dtype == tl.float32)
        tl.static_assert(tmp13.dtype == tl.float32)
        tl.static_assert(tmp12.dtype == tl.float32)
        tmp14 = tl_math.abs(tmp12)
        tl.static_assert(tmp14.dtype == tl.float32)
        tl.static_assert(tmp14.dtype == tl.float32)
        tmp15 = -tmp14
        tl.static_assert(tmp15.dtype == tl.float32)
        tl.static_assert(tmp15.dtype == tl.float32)
        tmp16 = libdevice.exp(tmp15)
        tl.static_assert(tmp16.dtype == tl.float32)
        tl.static_assert(tmp16.dtype == tl.float32)
        tmp17 = libdevice.log1p(tmp16)
        tl.static_assert(tmp17.dtype == tl.float32)
        tl.static_assert(tmp17.dtype == tl.float32)
        tmp18 = tmp13 - tmp17
        tl.static_assert(tmp18.dtype == tl.float32)
        tl.static_assert(tmp18.dtype == tl.float32)
        tmp19 = tmp11 * tmp18
        tl.static_assert(tmp19.dtype == tl.float32)
        tl.static_assert(tmp19.dtype == tl.float32)
        tmp20 = tmp9 + tmp19
        tl.static_assert(tmp20.dtype == tl.float32)
        tl.static_assert(tmp20.dtype == tl.float32)
        tmp21 = -tmp20
        tl.static_assert(tmp21.dtype == tl.float32)
        tl.static_assert(tmp21.dtype == tl.float32)
        tmp23 = tmp21 * tmp22
        tl.static_assert(tmp23.dtype == tl.float32)
        tl.static_assert(tmp23.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp26 = triton_helpers.minimum(tmp2, tmp25)
        tl.static_assert(tmp26.dtype == tl.float32)
        tl.static_assert(tmp26.dtype == tl.float32)
        tmp27 = tl_math.abs(tmp25)
        tl.static_assert(tmp27.dtype == tl.float32)
        tl.static_assert(tmp27.dtype == tl.float32)
        tmp28 = -tmp27
        tl.static_assert(tmp28.dtype == tl.float32)
        tl.static_assert(tmp28.dtype == tl.float32)
        tmp29 = libdevice.exp(tmp28)
        tl.static_assert(tmp29.dtype == tl.float32)
        tl.static_assert(tmp29.dtype == tl.float32)
        tmp30 = libdevice.log1p(tmp29)
        tl.static_assert(tmp30.dtype == tl.float32)
        tl.static_assert(tmp30.dtype == tl.float32)
        tmp31 = tmp26 - tmp30
        tl.static_assert(tmp31.dtype == tl.float32)
        tl.static_assert(tmp31.dtype == tl.float32)
        tmp32 = tmp24 * tmp31
        tl.static_assert(tmp32.dtype == tl.float32)
        tl.static_assert(tmp32.dtype == tl.float32)
        tl.static_assert(tmp10.dtype == tl.float32)
        tmp33 = tmp10 - tmp24
        tl.static_assert(tmp33.dtype == tl.float32)
        tl.static_assert(tmp33.dtype == tl.float32)
        tmp34 = -tmp25
        tl.static_assert(tmp34.dtype == tl.float32)
        tl.static_assert(tmp34.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp35 = triton_helpers.minimum(tmp2, tmp34)
        tl.static_assert(tmp35.dtype == tl.float32)
        tl.static_assert(tmp35.dtype == tl.float32)
        tl.static_assert(tmp34.dtype == tl.float32)
        tmp36 = tl_math.abs(tmp34)
        tl.static_assert(tmp36.dtype == tl.float32)
        tl.static_assert(tmp36.dtype == tl.float32)
        tmp37 = -tmp36
        tl.static_assert(tmp37.dtype == tl.float32)
        tl.static_assert(tmp37.dtype == tl.float32)
        tmp38 = libdevice.exp(tmp37)
        tl.static_assert(tmp38.dtype == tl.float32)
        tl.static_assert(tmp38.dtype == tl.float32)
        tmp39 = libdevice.log1p(tmp38)
        tl.static_assert(tmp39.dtype == tl.float32)
        tl.static_assert(tmp39.dtype == tl.float32)
        tmp40 = tmp35 - tmp39
        tl.static_assert(tmp40.dtype == tl.float32)
        tl.static_assert(tmp40.dtype == tl.float32)
        tmp41 = tmp33 * tmp40
        tl.static_assert(tmp41.dtype == tl.float32)
        tl.static_assert(tmp41.dtype == tl.float32)
        tmp42 = tmp32 + tmp41
        tl.static_assert(tmp42.dtype == tl.float32)
        tl.static_assert(tmp42.dtype == tl.float32)
        tmp43 = -tmp42
        tl.static_assert(tmp43.dtype == tl.float32)
        tl.static_assert(tmp43.dtype == tl.float32)
        tmp45 = tmp43 * tmp44
        tl.static_assert(tmp45.dtype == tl.float32)
        tl.static_assert(tmp45.dtype == tl.float32)
        tmp46 = tmp23 + tmp45
        tl.static_assert(tmp46.dtype == tl.float32)
        tl.static_assert(tmp46.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp49 = triton_helpers.minimum(tmp2, tmp48)
        tl.static_assert(tmp49.dtype == tl.float32)
        tl.static_assert(tmp49.dtype == tl.float32)
        tmp50 = tl_math.abs(tmp48)
        tl.static_assert(tmp50.dtype == tl.float32)
        tl.static_assert(tmp50.dtype == tl.float32)
        tmp51 = -tmp50
        tl.static_assert(tmp51.dtype == tl.float32)
        tl.static_assert(tmp51.dtype == tl.float32)
        tmp52 = libdevice.exp(tmp51)
        tl.static_assert(tmp52.dtype == tl.float32)
        tl.static_assert(tmp52.dtype == tl.float32)
        tmp53 = libdevice.log1p(tmp52)
        tl.static_assert(tmp53.dtype == tl.float32)
        tl.static_assert(tmp53.dtype == tl.float32)
        tmp54 = tmp49 - tmp53
        tl.static_assert(tmp54.dtype == tl.float32)
        tl.static_assert(tmp54.dtype == tl.float32)
        tmp55 = tmp47 * tmp54
        tl.static_assert(tmp55.dtype == tl.float32)
        tl.static_assert(tmp55.dtype == tl.float32)
        tl.static_assert(tmp10.dtype == tl.float32)
        tmp56 = tmp10 - tmp47
        tl.static_assert(tmp56.dtype == tl.float32)
        tl.static_assert(tmp56.dtype == tl.float32)
        tmp57 = -tmp48
        tl.static_assert(tmp57.dtype == tl.float32)
        tl.static_assert(tmp57.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp58 = triton_helpers.minimum(tmp2, tmp57)
        tl.static_assert(tmp58.dtype == tl.float32)
        tl.static_assert(tmp58.dtype == tl.float32)
        tl.static_assert(tmp57.dtype == tl.float32)
        tmp59 = tl_math.abs(tmp57)
        tl.static_assert(tmp59.dtype == tl.float32)
        tl.static_assert(tmp59.dtype == tl.float32)
        tmp60 = -tmp59
        tl.static_assert(tmp60.dtype == tl.float32)
        tl.static_assert(tmp60.dtype == tl.float32)
        tmp61 = libdevice.exp(tmp60)
        tl.static_assert(tmp61.dtype == tl.float32)
        tl.static_assert(tmp61.dtype == tl.float32)
        tmp62 = libdevice.log1p(tmp61)
        tl.static_assert(tmp62.dtype == tl.float32)
        tl.static_assert(tmp62.dtype == tl.float32)
        tmp63 = tmp58 - tmp62
        tl.static_assert(tmp63.dtype == tl.float32)
        tl.static_assert(tmp63.dtype == tl.float32)
        tmp64 = tmp56 * tmp63
        tl.static_assert(tmp64.dtype == tl.float32)
        tl.static_assert(tmp64.dtype == tl.float32)
        tmp65 = tmp55 + tmp64
        tl.static_assert(tmp65.dtype == tl.float32)
        tl.static_assert(tmp65.dtype == tl.float32)
        tmp66 = -tmp65
        tl.static_assert(tmp66.dtype == tl.float32)
        tl.static_assert(tmp66.dtype == tl.float32)
        tmp68 = tmp66 * tmp67
        tl.static_assert(tmp68.dtype == tl.float32)
        tl.static_assert(tmp68.dtype == tl.float32)
        tmp69 = tmp46 + tmp68
        tl.static_assert(tmp69.dtype == tl.float32)
        tl.static_assert(tmp69.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp72 = triton_helpers.minimum(tmp2, tmp71)
        tl.static_assert(tmp72.dtype == tl.float32)
        tl.static_assert(tmp72.dtype == tl.float32)
        tmp73 = tl_math.abs(tmp71)
        tl.static_assert(tmp73.dtype == tl.float32)
        tl.static_assert(tmp73.dtype == tl.float32)
        tmp74 = -tmp73
        tl.static_assert(tmp74.dtype == tl.float32)
        tl.static_assert(tmp74.dtype == tl.float32)
        tmp75 = libdevice.exp(tmp74)
        tl.static_assert(tmp75.dtype == tl.float32)
        tl.static_assert(tmp75.dtype == tl.float32)
        tmp76 = libdevice.log1p(tmp75)
        tl.static_assert(tmp76.dtype == tl.float32)
        tl.static_assert(tmp76.dtype == tl.float32)
        tmp77 = tmp72 - tmp76
        tl.static_assert(tmp77.dtype == tl.float32)
        tl.static_assert(tmp77.dtype == tl.float32)
        tmp78 = tmp70 * tmp77
        tl.static_assert(tmp78.dtype == tl.float32)
        tl.static_assert(tmp78.dtype == tl.float32)
        tl.static_assert(tmp10.dtype == tl.float32)
        tmp79 = tmp10 - tmp70
        tl.static_assert(tmp79.dtype == tl.float32)
        tl.static_assert(tmp79.dtype == tl.float32)
        tmp80 = -tmp71
        tl.static_assert(tmp80.dtype == tl.float32)
        tl.static_assert(tmp80.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp81 = triton_helpers.minimum(tmp2, tmp80)
        tl.static_assert(tmp81.dtype == tl.float32)
        tl.static_assert(tmp81.dtype == tl.float32)
        tl.static_assert(tmp80.dtype == tl.float32)
        tmp82 = tl_math.abs(tmp80)
        tl.static_assert(tmp82.dtype == tl.float32)
        tl.static_assert(tmp82.dtype == tl.float32)
        tmp83 = -tmp82
        tl.static_assert(tmp83.dtype == tl.float32)
        tl.static_assert(tmp83.dtype == tl.float32)
        tmp84 = libdevice.exp(tmp83)
        tl.static_assert(tmp84.dtype == tl.float32)
        tl.static_assert(tmp84.dtype == tl.float32)
        tmp85 = libdevice.log1p(tmp84)
        tl.static_assert(tmp85.dtype == tl.float32)
        tl.static_assert(tmp85.dtype == tl.float32)
        tmp86 = tmp81 - tmp85
        tl.static_assert(tmp86.dtype == tl.float32)
        tl.static_assert(tmp86.dtype == tl.float32)
        tmp87 = tmp79 * tmp86
        tl.static_assert(tmp87.dtype == tl.float32)
        tl.static_assert(tmp87.dtype == tl.float32)
        tmp88 = tmp78 + tmp87
        tl.static_assert(tmp88.dtype == tl.float32)
        tl.static_assert(tmp88.dtype == tl.float32)
        tmp89 = -tmp88
        tl.static_assert(tmp89.dtype == tl.float32)
        tl.static_assert(tmp89.dtype == tl.float32)
        tmp91 = tmp89 * tmp90
        tl.static_assert(tmp91.dtype == tl.float32)
        tl.static_assert(tmp91.dtype == tl.float32)
        tmp92 = tmp69 + tmp91
        tl.static_assert(tmp92.dtype == tl.float32)
        tl.static_assert(tmp92.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp95 = triton_helpers.minimum(tmp2, tmp94)
        tl.static_assert(tmp95.dtype == tl.float32)
        tl.static_assert(tmp95.dtype == tl.float32)
        tmp96 = tl_math.abs(tmp94)
        tl.static_assert(tmp96.dtype == tl.float32)
        tl.static_assert(tmp96.dtype == tl.float32)
        tmp97 = -tmp96
        tl.static_assert(tmp97.dtype == tl.float32)
        tl.static_assert(tmp97.dtype == tl.float32)
        tmp98 = libdevice.exp(tmp97)
        tl.static_assert(tmp98.dtype == tl.float32)
        tl.static_assert(tmp98.dtype == tl.float32)
        tmp99 = libdevice.log1p(tmp98)
        tl.static_assert(tmp99.dtype == tl.float32)
        tl.static_assert(tmp99.dtype == tl.float32)
        tmp100 = tmp95 - tmp99
        tl.static_assert(tmp100.dtype == tl.float32)
        tl.static_assert(tmp100.dtype == tl.float32)
        tmp101 = tmp93 * tmp100
        tl.static_assert(tmp101.dtype == tl.float32)
        tl.static_assert(tmp101.dtype == tl.float32)
        tl.static_assert(tmp10.dtype == tl.float32)
        tmp102 = tmp10 - tmp93
        tl.static_assert(tmp102.dtype == tl.float32)
        tl.static_assert(tmp102.dtype == tl.float32)
        tmp103 = -tmp94
        tl.static_assert(tmp103.dtype == tl.float32)
        tl.static_assert(tmp103.dtype == tl.float32)
        tl.static_assert(tmp2.dtype == tl.float32)
        tmp104 = triton_helpers.minimum(tmp2, tmp103)
        tl.static_assert(tmp104.dtype == tl.float32)
        tl.static_assert(tmp104.dtype == tl.float32)
        tl.static_assert(tmp103.dtype == tl.float32)
        tmp105 = tl_math.abs(tmp103)
        tl.static_assert(tmp105.dtype == tl.float32)
        tl.static_assert(tmp105.dtype == tl.float32)
        tmp106 = -tmp105
        tl.static_assert(tmp106.dtype == tl.float32)
        tl.static_assert(tmp106.dtype == tl.float32)
        tmp107 = libdevice.exp(tmp106)
        tl.static_assert(tmp107.dtype == tl.float32)
        tl.static_assert(tmp107.dtype == tl.float32)
        tmp108 = libdevice.log1p(tmp107)
        tl.static_assert(tmp108.dtype == tl.float32)
        tl.static_assert(tmp108.dtype == tl.float32)
        tmp109 = tmp104 - tmp108
        tl.static_assert(tmp109.dtype == tl.float32)
        tl.static_assert(tmp109.dtype == tl.float32)
        tmp110 = tmp102 * tmp109
        tl.static_assert(tmp110.dtype == tl.float32)
        tl.static_assert(tmp110.dtype == tl.float32)
        tmp111 = tmp101 + tmp110
        tl.static_assert(tmp111.dtype == tl.float32)
        tl.static_assert(tmp111.dtype == tl.float32)
        tmp112 = -tmp111
        tl.static_assert(tmp112.dtype == tl.float32)
        tl.static_assert(tmp112.dtype == tl.float32)
        tmp114 = tmp112 * tmp113
        tl.static_assert(tmp114.dtype == tl.float32)
        tl.static_assert(tmp114.dtype == tl.float32)
        tmp115 = tmp92 + tmp114
        tl.static_assert(tmp115.dtype == tl.float32)
        tl.static_assert(tmp115.dtype == tl.float32)
        tl.store(out_ptr0 + (x0), tmp115, x0_mask)
''', device_str='npu')


# kernel path: /tmp/torchinductor_root/v2/cv2qwi5t4xzr6pm5eursx3qe7gkcvvajczftfxsmztuof76cye67.py
# Topologically Sorted Source Nodes: [multilabel_soft_margin_loss], Original ATen: [aten.div, aten.mean]
# Source node to ATen node mapping:
#   multilabel_soft_margin_loss => div, mean
# Graph fragment:
#   %sum_1 : Tensor "f32[5][1]npu:0" = PlaceHolder[target=sum_1]
#   %div : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, 5), kwargs = {})
#   %mean : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mean.default](args = (%div,), kwargs = {})
#   return %mean
# SchedulerNodes: [SchedulerNode(name='op1')]

triton_poi_fused_div_mean_1 = async_compile.triton('triton_poi_fused_div_mean_1', '''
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
    size_hints=[1, 1], tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_mean_1', 'mutated_arg_names': [], 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'split_axis': [], 'tiling_axis': [], 'no_loop_axis': [], 'axis_names': [], 'axis_static_values': (), 'low_dims': set(), 'num_load': 5, 'num_store': 0, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': None, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': (), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_mean_1(in_ptr0, out_ptr0):
    tmp0 = tl.load(in_ptr0 + tl.arange(0,1) +  (0))
    tl.static_assert(tmp0.dtype == tl.float32)
    tmp1 = tl.reshape(tmp0, [1 ])
    tl.static_assert(tmp1.dtype == tl.float32)
    tmp4 = tl.load(in_ptr0 + tl.arange(0,1) +  (1))
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp5 = tl.reshape(tmp4, [1 ])
    tl.static_assert(tmp5.dtype == tl.float32)
    tmp8 = tl.load(in_ptr0 + tl.arange(0,1) +  (2))
    tl.static_assert(tmp8.dtype == tl.float32)
    tmp9 = tl.reshape(tmp8, [1 ])
    tl.static_assert(tmp9.dtype == tl.float32)
    tmp12 = tl.load(in_ptr0 + tl.arange(0,1) +  (3))
    tl.static_assert(tmp12.dtype == tl.float32)
    tmp13 = tl.reshape(tmp12, [1 ])
    tl.static_assert(tmp13.dtype == tl.float32)
    tmp16 = tl.load(in_ptr0 + tl.arange(0,1) +  (4))
    tl.static_assert(tmp16.dtype == tl.float32)
    tmp17 = tl.reshape(tmp16, [1 ])
    tl.static_assert(tmp17.dtype == tl.float32)
    tmp2 = tl.full([], 0.2, tl.float32)
    tl.static_assert(tmp2.dtype == tl.float32)
    tl.static_assert(tmp2.dtype == tl.float32)
    tmp3 = tmp1 * tmp2
    tl.static_assert(tmp3.dtype == tl.float32)
    tl.static_assert(tmp3.dtype == tl.float32)
    tl.static_assert(tmp2.dtype == tl.float32)
    tmp6 = tmp5 * tmp2
    tl.static_assert(tmp6.dtype == tl.float32)
    tl.static_assert(tmp6.dtype == tl.float32)
    tmp7 = tmp3 + tmp6
    tl.static_assert(tmp7.dtype == tl.float32)
    tl.static_assert(tmp7.dtype == tl.float32)
    tl.static_assert(tmp2.dtype == tl.float32)
    tmp10 = tmp9 * tmp2
    tl.static_assert(tmp10.dtype == tl.float32)
    tl.static_assert(tmp10.dtype == tl.float32)
    tmp11 = tmp7 + tmp10
    tl.static_assert(tmp11.dtype == tl.float32)
    tl.static_assert(tmp11.dtype == tl.float32)
    tl.static_assert(tmp2.dtype == tl.float32)
    tmp14 = tmp13 * tmp2
    tl.static_assert(tmp14.dtype == tl.float32)
    tl.static_assert(tmp14.dtype == tl.float32)
    tmp15 = tmp11 + tmp14
    tl.static_assert(tmp15.dtype == tl.float32)
    tl.static_assert(tmp15.dtype == tl.float32)
    tl.static_assert(tmp2.dtype == tl.float32)
    tmp18 = tmp17 * tmp2
    tl.static_assert(tmp18.dtype == tl.float32)
    tl.static_assert(tmp18.dtype == tl.float32)
    tmp19 = tmp15 + tmp18
    tl.static_assert(tmp19.dtype == tl.float32)
    tl.static_assert(tmp19.dtype == tl.float32)
    tmp20 = tl.full([], 5.0, tl.float32)
    tl.static_assert(tmp20.dtype == tl.float32)
    tl.static_assert(tmp20.dtype == tl.float32)
    tmp21 = (tmp19 / tmp20)
    tl.static_assert(tmp21.dtype == tl.float32)
    tl.static_assert(tmp21.dtype == tl.float32)
    tl.store(out_ptr0 + (tl.arange(0,1)), tmp21, None)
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
        arg0_1, arg1_1, arg2_1 = args
        args.clear()
        with torch.npu.utils.device(0):
            torch.npu.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg2_1 = copy_if_misaligned(arg2_1)
            buf0 = empty_strided_npu((5, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [multilabel_soft_margin_loss], Original ATen: [aten.log_sigmoid_forward, aten.mul, aten.rsub, aten.neg, aten.add, aten.sum]
            # [Provenance debug handles] triton_poi_fused_add_log_sigmoid_forward_mul_ne_0:1
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_log_sigmoid_forward_mul_ne_0.run(arg1_1, arg0_1, arg2_1, buf0, 5, stream=raw_stream0)
            del arg0_1
            del arg1_1
            del arg2_1
            buf1 = empty_strided_npu((), (), torch.float32)
            # Topologically Sorted Source Nodes: [multilabel_soft_margin_loss], Original ATen: [aten.div, aten.mean]
            # [Provenance debug handles] triton_poi_fused_div_mean_1:2
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mean_1.run(buf0, buf1, stream=raw_stream0)
            del buf0
        return (buf1, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((5, 5), (5, 1), device='npu:0', dtype=torch.float32)
    arg1_1 = rand_strided((5, 5), (5, 1), device='npu:0', dtype=torch.float32)
    arg2_1 = rand_strided((5, 5), (5, 1), device='npu:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='npu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
