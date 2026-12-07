# AOT ID: ['4_inference']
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


# kernel path: /tmp/torchinductor_root/vu/cvu3pqze62z2kqetfvn5rlnybydx6snz4xp7nh2r5lsx6snhaa7a.py
# Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.lift_fresh, aten.where, aten.sum]
# Source node to ATen node mapping:
#   var => expand, full_default, sum_2, where
# Graph fragment:
#   %arg1_1 : Tensor "b8[5, 5, 1][5, 1, 1]npu:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "i64[5, 5, 5][25, 5, 1]npu:0" = PlaceHolder[target=arg0_1]
#   %expand : Tensor "b8[5, 5, 5][5, 1, 0]npu:0"[num_users=3] = call_function[target=torch.ops.aten.expand.default](args = (%arg1_1, [5, 5, 5]), kwargs = {})
#   %full_default : Tensor "i64[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: npu:0, pin_memory: False})
#   %where : Tensor "i64[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand, %arg0_1, %full_default), kwargs = {})
#   %sum_2 : Tensor "f32[1, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where, [0, 1, 2], True), kwargs = {dtype: torch.float32})
#   return %buf1
triton_per_fused_expand_lift_fresh_sum_where_0 = async_compile.triton('triton_per_fused_expand_lift_fresh_sum_where_0', '''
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
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_expand_lift_fresh_sum_where_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': set(), 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_per_fused_expand_lift_fresh_sum_where_0(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 5
    r0_numel = 25
    R0_BLOCK: tl.constexpr = 32
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x0 + (r0_1 // 5)), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tl.static_assert(tmp0.dtype == tl.int1)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 25*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.full([1, 1], 0, tl.int64)
    tl.static_assert(tmp2.dtype == tl.int64)
    tl.static_assert(tmp2.dtype == tl.int64)
    tl.static_assert(tmp2.shape == (1, 1))
    tmp3 = tl.where(tmp0, tmp1, tmp2)
    tl.static_assert(tmp3.dtype == tl.int64)
    tl.static_assert(tmp3.dtype == tl.int64)
    tl.static_assert(tmp3.shape == (XBLOCK, R0_BLOCK))
    tmp4 = tmp3.to(tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tl.static_assert(tmp4.shape == (XBLOCK, R0_BLOCK))
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tl.static_assert(tmp5.dtype == tl.float32)
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tl.static_assert(tmp7.dtype == tl.float32)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.static_assert(tmp8.dtype == tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='npu')


# kernel path: /tmp/torchinductor_root/qk/cqkppvv6ktbft7iknsh3wvtsuc473izt4j2oocqxsms2dcchemhl.py
# Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.lift_fresh, aten.where, aten.sum]
# Source node to ATen node mapping:
#   var => expand, full_default, sum_2, where
# Graph fragment:
#   %buf1 : Tensor "f32[1, 1, 1, 5][5, 5, 5, 1]npu:0" = PlaceHolder[target=buf1]
#   %expand : Tensor "b8[5, 5, 5][5, 1, 0]npu:0"[num_users=3] = call_function[target=torch.ops.aten.expand.default](args = (%arg1_1, [5, 5, 5]), kwargs = {})
#   %full_default : Tensor "i64[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: npu:0, pin_memory: False})
#   %where : Tensor "i64[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand, %arg0_1, %full_default), kwargs = {})
#   %sum_2 : Tensor "f32[1, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where, [0, 1, 2], True), kwargs = {dtype: torch.float32})
#   return %sum_2
# SchedulerNodes: [SchedulerNode(name='op2')]

triton_per_fused_expand_lift_fresh_sum_where_1 = async_compile.triton('triton_per_fused_expand_lift_fresh_sum_where_1', '''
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

@triton_heuristics.persistent_reduction(
    size_hints={'r0': 5},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'r0_numel': 'i32', 'R0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_expand_lift_fresh_sum_where_1', 'mutated_arg_names': [], 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'split_axis': [0], 'tiling_axis': [0], 'no_loop_axis': [], 'axis_names': ['r0'], 'axis_static_values': (('r0', 5),), 'low_dims': {0}, 'num_load': 1, 'num_store': 0, 'num_reduction': 1, 'atomic_add_found': False, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('R0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused_expand_lift_fresh_sum_where_1(in_ptr0, out_ptr0, r0_numel, R0BLOCK):
    R0BLOCK_SUB: tl.constexpr = 5
    r0_offset = tl.program_id(0) * R0BLOCK
    base_r0= tl.arange(0, R0BLOCK_SUB)
    loops_r0 = (R0BLOCK + R0BLOCK_SUB - 1) // R0BLOCK_SUB
    r0 = base_r0
    r0_mask = True
    tmp0 = tl.load(in_ptr0 + (r0), None)
    tl.static_assert(tmp0.dtype == tl.float32)
    tmp2 = triton_helpers.promote_to_tensor(tl.sum(tmp0, 0))
    tl.static_assert(tmp2.dtype == tl.float32)
    tl.store(out_ptr0 + (tl.arange(0,1)), tmp2, None)
''', device_str='npu')


# kernel path: /tmp/torchinductor_root/wq/cwq75ndrjeq2rtzuclp4dy7iz4zmtalwp2irmcr6go57hrodiog4.py
# Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.sum]
# Source node to ATen node mapping:
#   var => expand, sum_1
# Graph fragment:
#   %arg1_1 : Tensor "b8[5, 5, 1][5, 1, 1]npu:0" = PlaceHolder[target=arg1_1]
#   %expand : Tensor "b8[5, 5, 5][5, 1, 0]npu:0"[num_users=3] = call_function[target=torch.ops.aten.expand.default](args = (%arg1_1, [5, 5, 5]), kwargs = {})
#   %sum_1 : Tensor "i64[1, 1, 1][1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%expand, None, True), kwargs = {})
#   return %buf3
triton_per_fused_expand_sum_2 = async_compile.triton('triton_per_fused_expand_sum_2', '''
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
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*i64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_expand_sum_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': set(), 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_per_fused_expand_sum_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 5
    r0_numel = 25
    R0_BLOCK: tl.constexpr = 32
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x0 + ((r0_1 % 5))), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
    tmp1 = tmp0.to(tl.int64)
    tl.static_assert(tmp1.dtype == tl.int64)
    tl.static_assert(tmp1.dtype == tl.int64)
    tl.static_assert(tmp1.shape == (XBLOCK, R0_BLOCK))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tl.static_assert(tmp2.dtype == tl.int64)
    tmp4 = tl.where(r0_mask & xmask, tmp2, 0)
    tl.static_assert(tmp4.dtype == tl.int64)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.int64)
    tl.static_assert(tmp5.dtype == tl.int64)
    tl.store(out_ptr0 + (x0), tmp5, xmask)
''', device_str='npu')


# kernel path: /tmp/torchinductor_root/ge/cgetaheujtfbcy3fjegfp7vv6aq3bnrknli2lfe5mvonow5utjnp.py
# Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.sum]
# Source node to ATen node mapping:
#   var => expand, sum_1
# Graph fragment:
#   %buf3 : Tensor "i64[1, 1, 1, 5][5, 5, 5, 1]npu:0" = PlaceHolder[target=buf3]
#   %expand : Tensor "b8[5, 5, 5][5, 1, 0]npu:0"[num_users=3] = call_function[target=torch.ops.aten.expand.default](args = (%arg1_1, [5, 5, 5]), kwargs = {})
#   %sum_1 : Tensor "i64[1, 1, 1][1, 1, 1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%expand, None, True), kwargs = {})
#   return %sum_1
# SchedulerNodes: [SchedulerNode(name='op4')]

triton_per_fused_expand_sum_3 = async_compile.triton('triton_per_fused_expand_sum_3', '''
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

@triton_heuristics.persistent_reduction(
    size_hints={'r0': 5},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'r0_numel': 'i32', 'R0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_expand_sum_3', 'mutated_arg_names': [], 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'split_axis': [0], 'tiling_axis': [0], 'no_loop_axis': [], 'axis_names': ['r0'], 'axis_static_values': (('r0', 5),), 'low_dims': {0}, 'num_load': 1, 'num_store': 0, 'num_reduction': 1, 'atomic_add_found': False, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.int64, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('R0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused_expand_sum_3(in_ptr0, out_ptr0, r0_numel, R0BLOCK):
    R0BLOCK_SUB: tl.constexpr = 5
    r0_offset = tl.program_id(0) * R0BLOCK
    base_r0= tl.arange(0, R0BLOCK_SUB)
    loops_r0 = (R0BLOCK + R0BLOCK_SUB - 1) // R0BLOCK_SUB
    r0 = base_r0
    r0_mask = True
    tmp0 = tl.load(in_ptr0 + (r0), None)
    tl.static_assert(tmp0.dtype == tl.int64)
    tmp2 = triton_helpers.promote_to_tensor(tl.sum(tmp0, 0))
    tl.static_assert(tmp2.dtype == tl.int64)
    tl.store(out_ptr0 + (tl.arange(0,1)), tmp2, None)
''', device_str='npu')


# kernel path: /tmp/torchinductor_root/as/cas42hjwcdlczrjrxiqmro6povqjksaj2xwtr5hcthoanttbywit.py
# Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.div, aten.sub, aten.mul, aten.lift_fresh, aten.where, aten.sum]
# Source node to ATen node mapping:
#   var => div, expand, full_default_1, mul, sub, sum_3, where_1
# Graph fragment:
#   %arg1_1 : Tensor "b8[5, 5, 1][5, 1, 1]npu:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "i64[5, 5, 5][25, 5, 1]npu:0" = PlaceHolder[target=arg0_1]
#   %sum_2 : Tensor "f32[1, 1, 1][1, 1, 1]npu:0" = PlaceHolder[target=sum_2]
#   %sum_1 : Tensor "i64[1, 1, 1][1, 1, 1]npu:0" = PlaceHolder[target=sum_1]
#   %expand : Tensor "b8[5, 5, 5][5, 1, 0]npu:0"[num_users=3] = call_function[target=torch.ops.aten.expand.default](args = (%arg1_1, [5, 5, 5]), kwargs = {})
#   %div : Tensor "f32[1, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_2, %sum_1), kwargs = {})
#   %sub : Tensor "f32[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %div), kwargs = {})
#   %mul : Tensor "f32[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %sub), kwargs = {})
#   %full_default_1 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %where_1 : Tensor "f32[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand, %mul, %full_default_1), kwargs = {})
#   %sum_3 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_1, [0, 1, 2]), kwargs = {dtype: torch.float32})
#   return %buf6
triton_per_fused_div_expand_lift_fresh_mul_sub_sum_where_4 = async_compile.triton('triton_per_fused_div_expand_lift_fresh_mul_sub_sum_where_4', '''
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
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_div_expand_lift_fresh_mul_sub_sum_where_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': set(), 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'requires_no_linear_block_remap': True, 'npu_kernel_type': 'simd_simt_mix', 'split_axis': [0], 'tiling_axis': [0, 1], 'low_dims': [1], 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'axis_names': ['x', 'r0_']},
)
@triton.jit
def triton_per_fused_div_expand_lift_fresh_mul_sub_sum_where_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 5
    r0_numel = 25
    R0_BLOCK: tl.constexpr = 32
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (5*x0 + (r0_1 // 5)), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tl.static_assert(tmp0.dtype == tl.int1)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 25*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (0))
    tl.static_assert(tmp3.dtype == tl.float32)
    tmp4 = tl.broadcast_to(tmp3, [1, 1])
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp5 = tl.load(in_ptr3 + (0))
    tl.static_assert(tmp5.dtype == tl.int64)
    tmp6 = tl.broadcast_to(tmp5, [1, 1])
    tl.static_assert(tmp6.dtype == tl.int64)
    tmp2 = tmp1.to(tl.float32)
    tl.static_assert(tmp2.dtype == tl.float32)
    tl.static_assert(tmp2.dtype == tl.float32)
    tl.static_assert(tmp2.shape == (XBLOCK, R0_BLOCK))
    tmp7 = tmp6.to(tl.float32)
    tl.static_assert(tmp7.dtype == tl.float32)
    tl.static_assert(tmp7.dtype == tl.float32)
    tl.static_assert(tmp7.shape == (1, 1))
    tmp8 = (tmp4 / tmp7)
    tl.static_assert(tmp8.dtype == tl.float32)
    tl.static_assert(tmp8.dtype == tl.float32)
    tl.static_assert(tmp8.shape == (1, 1))
    tmp9 = tmp2 - tmp8
    tl.static_assert(tmp9.dtype == tl.float32)
    tl.static_assert(tmp9.dtype == tl.float32)
    tl.static_assert(tmp9.shape == (XBLOCK, R0_BLOCK))
    tl.static_assert(tmp2.dtype == tl.float32)
    tl.static_assert(tmp2.shape == (XBLOCK, R0_BLOCK))
    tl.static_assert(tmp7.dtype == tl.float32)
    tl.static_assert(tmp7.shape == (1, 1))
    tl.static_assert(tmp8.dtype == tl.float32)
    tl.static_assert(tmp8.shape == (1, 1))
    tl.static_assert(tmp9.dtype == tl.float32)
    tl.static_assert(tmp9.shape == (XBLOCK, R0_BLOCK))
    tmp10 = tmp9 * tmp9
    tl.static_assert(tmp10.dtype == tl.float32)
    tl.static_assert(tmp10.dtype == tl.float32)
    tl.static_assert(tmp10.shape == (XBLOCK, R0_BLOCK))
    tmp11 = tl.full([1, 1], 0.0, tl.float32)
    tl.static_assert(tmp11.dtype == tl.float32)
    tl.static_assert(tmp11.dtype == tl.float32)
    tl.static_assert(tmp11.shape == (1, 1))
    tmp12 = tl.where(tmp0, tmp10, tmp11)
    tl.static_assert(tmp12.dtype == tl.float32)
    tl.static_assert(tmp12.dtype == tl.float32)
    tl.static_assert(tmp12.shape == (XBLOCK, R0_BLOCK))
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tl.static_assert(tmp13.dtype == tl.float32)
    tmp15 = tl.where(r0_mask & xmask, tmp13, 0)
    tl.static_assert(tmp15.dtype == tl.float32)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tl.static_assert(tmp16.dtype == tl.float32)
    tl.store(out_ptr0 + (x0), tmp16, xmask)
''', device_str='npu')


# kernel path: /tmp/torchinductor_root/67/c67imiubmiluyyxwuoggkk652jju2ualqw3eehhxhbv44mnxzr63.py
# Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.div, aten.sub, aten.mul, aten.lift_fresh, aten.where, aten.sum, aten.view, aten._to_copy, aten.new_zeros, aten.maximum]
# Source node to ATen node mapping:
#   var => convert_element_type, div, div_1, expand, full_default_1, full_default_2, maximum, mul, sub, sub_1, sum_3, view, where_1
# Graph fragment:
#   %buf6 : Tensor "f32[5][1]npu:0" = PlaceHolder[target=buf6]
#   %sum_3 : Tensor "f32[][]npu:0" = PlaceHolder[target=sum_3]
#   %sum_1 : Tensor "i64[1, 1, 1][1, 1, 1]npu:0" = PlaceHolder[target=sum_1]
#   %expand : Tensor "b8[5, 5, 5][5, 1, 0]npu:0"[num_users=3] = call_function[target=torch.ops.aten.expand.default](args = (%arg1_1, [5, 5, 5]), kwargs = {})
#   %div : Tensor "f32[1, 1, 1][1, 1, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_2, %sum_1), kwargs = {})
#   %sub : Tensor "f32[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %div), kwargs = {})
#   %mul : Tensor "f32[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %sub), kwargs = {})
#   %full_default_1 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %where_1 : Tensor "f32[5, 5, 5][25, 5, 1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand, %mul, %full_default_1), kwargs = {})
#   %sum_3 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where_1, [0, 1, 2]), kwargs = {dtype: torch.float32})
#   %view : Tensor "i64[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_1, []), kwargs = {})
#   %convert_element_type : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, 1.0), kwargs = {})
#   %full_default_2 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %maximum : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.maximum.default](args = (%sub_1, %full_default_2), kwargs = {})
#   %div_1 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_3, %maximum), kwargs = {})
#   return %sum_3,%div_1
# SchedulerNodes: [SchedulerNode(name='op7'), SchedulerNode(name='op8')]

triton_per_fused__to_copy_div_expand_lift_fresh_5 = async_compile.triton('triton_per_fused__to_copy_div_expand_lift_fresh_5', '''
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

@triton_heuristics.persistent_reduction(
    size_hints={'r0': 5},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'r0_numel': 'i32', 'R0BLOCK': 'i32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_div_expand_lift_fresh_5', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'split_axis': [0], 'tiling_axis': [0], 'no_loop_axis': [], 'axis_names': ['r0'], 'axis_static_values': (('r0', 5),), 'low_dims': {0}, 'num_load': 2, 'num_store': -1, 'num_reduction': 1, 'atomic_add_found': False, 'numof_reduction_axis': 1, 'split_axis_dtype': torch.float32, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': ('R0BLOCK',), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()}
)
@triton.jit
def triton_per_fused__to_copy_div_expand_lift_fresh_5(in_out_ptr0, in_ptr0, in_ptr1, r0_numel, R0BLOCK):
    R0BLOCK_SUB: tl.constexpr = 5
    r0_offset = tl.program_id(0) * R0BLOCK
    base_r0= tl.arange(0, R0BLOCK_SUB)
    loops_r0 = (R0BLOCK + R0BLOCK_SUB - 1) // R0BLOCK_SUB
    r0 = base_r0
    r0_mask = True
    tmp0 = tl.load(in_ptr0 + (r0), None)
    tl.static_assert(tmp0.dtype == tl.float32)
    tmp3 = tl.load(in_ptr1 + tl.arange(0,1) +  (0))
    tl.static_assert(tmp3.dtype == tl.int64)
    tmp4 = tl.reshape(tmp3, [1 ])
    tl.static_assert(tmp4.dtype == tl.int64)
    tmp2 = triton_helpers.promote_to_tensor(tl.sum(tmp0, 0))
    tl.static_assert(tmp2.dtype == tl.float32)
    tmp5 = tmp4.to(tl.float32)
    tl.static_assert(tmp5.dtype == tl.float32)
    tl.static_assert(tmp5.dtype == tl.float32)
    tmp6 = tl.full([1], 1.0, tl.float32)
    tl.static_assert(tmp6.dtype == tl.float32)
    tl.static_assert(tmp6.dtype == tl.float32)
    tmp7 = tmp5 - tmp6
    tl.static_assert(tmp7.dtype == tl.float32)
    tl.static_assert(tmp7.dtype == tl.float32)
    tmp8 = tl.full([1], 0.0, tl.float32)
    tl.static_assert(tmp8.dtype == tl.float32)
    tl.static_assert(tmp8.dtype == tl.float32)
    tmp9 = triton_helpers.maximum(tmp7, tmp8)
    tl.static_assert(tmp9.dtype == tl.float32)
    tl.static_assert(tmp9.dtype == tl.float32)
    tmp10 = (tmp2 / tmp9)
    tl.static_assert(tmp10.dtype == tl.float32)
    tl.static_assert(tmp10.dtype == tl.float32)
    tl.store(in_out_ptr0 + (tl.arange(0,1)), tmp10, None)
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
        arg0_1, arg1_1 = args
        args.clear()
        with torch.npu.utils.device(0):
            torch.npu.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf1 = empty_strided_npu((1, 1, 1, 5), (5, 5, 5, 1), torch.float32)
            # Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.lift_fresh, aten.where, aten.sum]
            # [Provenance debug handles] triton_per_fused_expand_lift_fresh_sum_where_0:1
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_expand_lift_fresh_sum_where_0.run(arg1_1, arg0_1, buf1, 5, 25, stream=raw_stream0)
            buf2 = empty_strided_npu((1, 1, 1), (1, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.lift_fresh, aten.where, aten.sum]
            # [Provenance debug handles] triton_per_fused_expand_lift_fresh_sum_where_1:2
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_expand_lift_fresh_sum_where_1.run(buf1, buf2, 5, stream=raw_stream0)
            del buf1
            buf3 = empty_strided_npu((1, 1, 1, 5), (5, 5, 5, 1), torch.int64)
            # Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.sum]
            # [Provenance debug handles] triton_per_fused_expand_sum_2:3
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_expand_sum_2.run(arg1_1, buf3, 5, 25, stream=raw_stream0)
            buf4 = empty_strided_npu((1, 1, 1), (1, 1, 1), torch.int64)
            # Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.sum]
            # [Provenance debug handles] triton_per_fused_expand_sum_3:4
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_expand_sum_3.run(buf3, buf4, 5, stream=raw_stream0)
            del buf3
            buf6 = empty_strided_npu((5, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.div, aten.sub, aten.mul, aten.lift_fresh, aten.where, aten.sum]
            # [Provenance debug handles] triton_per_fused_div_expand_lift_fresh_mul_sub_sum_where_4:5
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_div_expand_lift_fresh_mul_sub_sum_where_4.run(arg1_1, arg0_1, buf2, buf4, buf6, 5, 25, stream=raw_stream0)
            del arg0_1
            del arg1_1
            buf7 = reinterpret_tensor(buf2, (), (), 0); del buf2  # reuse
            buf8 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [var], Original ATen: [aten.expand, aten.div, aten.sub, aten.mul, aten.lift_fresh, aten.where, aten.sum, aten.view, aten._to_copy, aten.new_zeros, aten.maximum]
            # [Provenance debug handles] triton_per_fused__to_copy_div_expand_lift_fresh_5:6
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_div_expand_lift_fresh_5.run(buf8, buf6, buf4, 5, stream=raw_stream0)
            del buf4
            del buf6
        return (buf8, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((5, 5, 5), (25, 5, 1), device='npu:0', dtype=torch.int64)
    arg1_1 = rand_strided((5, 5, 1), (5, 1, 1), device='npu:0', dtype=torch.bool)
    return [arg0_1, arg1_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='npu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
