# AOT ID: ['2_inference']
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


# kernel path: /tmp/torchinductor_root/pq/cpqed5migquysqovh2orwpniyd62zrdbjaahcblwnxnzhy5l5eod.py
# Topologically Sorted Source Nodes: [multilabel_soft_margin_loss], Original ATen: [aten.log_sigmoid_forward, aten.mul, aten.rsub, aten.neg, aten.add, aten.sum, aten.div, aten.mean]
# Source node to ATen node mapping:
#   multilabel_soft_margin_loss => abs_1, abs_2, add, div, exp, exp_1, full_default, full_default_1, log1p, log1p_1, mean, minimum, minimum_1, mul, mul_1, mul_2, neg, neg_1, neg_2, neg_3, sub, sub_1, sub_2, sum_1
# Graph fragment:
#   %arg1_1 : Tensor "f32[5][1]npu:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f32[5][1]npu:0" = PlaceHolder[target=arg0_1]
#   %arg2_1 : Tensor "f32[5][1]npu:0" = PlaceHolder[target=arg2_1]
#   %sum_1 : Tensor "f32[][]npu:0" = PlaceHolder[target=sum_1]
#   %full_default : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %minimum : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%full_default, %arg0_1), kwargs = {})
#   %abs_1 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%arg0_1,), kwargs = {})
#   %neg : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%abs_1,), kwargs = {})
#   %exp : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg,), kwargs = {})
#   %log1p : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp,), kwargs = {})
#   %sub : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%minimum, %log1p), kwargs = {})
#   %mul : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %sub), kwargs = {})
#   %sub_1 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg1_1), kwargs = {})
#   %full_default_1 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: npu:0, pin_memory: False})
#   %neg_1 : Tensor "f32[5][1]npu:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%arg0_1,), kwargs = {})
#   %minimum_1 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%full_default_1, %neg_1), kwargs = {})
#   %abs_2 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%neg_1,), kwargs = {})
#   %neg_2 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%abs_2,), kwargs = {})
#   %exp_1 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %log1p_1 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.log1p.default](args = (%exp_1,), kwargs = {})
#   %sub_2 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%minimum_1, %log1p_1), kwargs = {})
#   %mul_1 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %sub_2), kwargs = {})
#   %add : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul, %mul_1), kwargs = {})
#   %neg_3 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add,), kwargs = {})
#   %mul_2 : Tensor "f32[5][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_3, %arg2_1), kwargs = {})
#   %sum_1 : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_2, [0]), kwargs = {})
#   %div : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, 5), kwargs = {})
#   %mean : Tensor "f32[][]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mean.default](args = (%div,), kwargs = {})
#   return %sum_1,%mean
# SchedulerNodes: [SchedulerNode(name='op0'), SchedulerNode(name='op1')]

triton_poi_fused_add_div_log_sigmoid_forward_me_0 = async_compile.triton('triton_poi_fused_add_div_log_sigmoid_forward_me_0', '''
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
    size_hints=[1, 1], tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=56, cc='Ascend950PR_9579', major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=None, warp_size=None), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'mix_mode': 'aiv', 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'GridNpu', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_log_sigmoid_forward_me_0', 'mutated_arg_names': ['in_out_ptr0'], 'backend_hash': 'B692356DE12406481BF983C430C437EC40749B6CD9E9DBB288C9B81BB5B66BB8', 'split_axis': [], 'tiling_axis': [], 'no_loop_axis': [], 'axis_names': [], 'axis_static_values': (), 'low_dims': set(), 'num_load': 15, 'num_store': -1, 'num_reduction': 0, 'atomic_add_found': False, 'numof_reduction_axis': 0, 'split_axis_dtype': None, 'dual_reduction': False, 'npu_kernel_type': 'simt_template', 'traced_graph_hash': 'TRACED_GRAPH_HASH', 'traced_graph_dir': 'TRACED_GRAPH_DIR', 'are_deterministic_algorithms_enabled': False, 'runtime_block_arg_names': (), 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': False, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'group_enabled': False, 'group_template': None, 'group_workload': None, 'primary_group_axis': None, 'static_split_axes': (), 'secondary_runtime_symbolic_axes': (), 'group_features': ()},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_log_sigmoid_forward_me_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2):
    tmp0 = tl.load(in_ptr0 + tl.arange(0,1) +  (0))
    tl.static_assert(tmp0.dtype == tl.float32)
    tmp1 = tl.reshape(tmp0, [1 ])
    tl.static_assert(tmp1.dtype == tl.float32)
    tmp2 = tl.load(in_ptr1 + tl.arange(0,1) +  (0))
    tl.static_assert(tmp2.dtype == tl.float32)
    tmp3 = tl.reshape(tmp2, [1 ])
    tl.static_assert(tmp3.dtype == tl.float32)
    tmp24 = tl.load(in_ptr2 + tl.arange(0,1) +  (0))
    tl.static_assert(tmp24.dtype == tl.float32)
    tmp25 = tl.reshape(tmp24, [1 ])
    tl.static_assert(tmp25.dtype == tl.float32)
    tmp27 = tl.load(in_ptr0 + tl.arange(0,1) +  (1))
    tl.static_assert(tmp27.dtype == tl.float32)
    tmp28 = tl.reshape(tmp27, [1 ])
    tl.static_assert(tmp28.dtype == tl.float32)
    tmp29 = tl.load(in_ptr1 + tl.arange(0,1) +  (1))
    tl.static_assert(tmp29.dtype == tl.float32)
    tmp30 = tl.reshape(tmp29, [1 ])
    tl.static_assert(tmp30.dtype == tl.float32)
    tmp49 = tl.load(in_ptr2 + tl.arange(0,1) +  (1))
    tl.static_assert(tmp49.dtype == tl.float32)
    tmp50 = tl.reshape(tmp49, [1 ])
    tl.static_assert(tmp50.dtype == tl.float32)
    tmp53 = tl.load(in_ptr0 + tl.arange(0,1) +  (2))
    tl.static_assert(tmp53.dtype == tl.float32)
    tmp54 = tl.reshape(tmp53, [1 ])
    tl.static_assert(tmp54.dtype == tl.float32)
    tmp55 = tl.load(in_ptr1 + tl.arange(0,1) +  (2))
    tl.static_assert(tmp55.dtype == tl.float32)
    tmp56 = tl.reshape(tmp55, [1 ])
    tl.static_assert(tmp56.dtype == tl.float32)
    tmp75 = tl.load(in_ptr2 + tl.arange(0,1) +  (2))
    tl.static_assert(tmp75.dtype == tl.float32)
    tmp76 = tl.reshape(tmp75, [1 ])
    tl.static_assert(tmp76.dtype == tl.float32)
    tmp79 = tl.load(in_ptr0 + tl.arange(0,1) +  (3))
    tl.static_assert(tmp79.dtype == tl.float32)
    tmp80 = tl.reshape(tmp79, [1 ])
    tl.static_assert(tmp80.dtype == tl.float32)
    tmp81 = tl.load(in_ptr1 + tl.arange(0,1) +  (3))
    tl.static_assert(tmp81.dtype == tl.float32)
    tmp82 = tl.reshape(tmp81, [1 ])
    tl.static_assert(tmp82.dtype == tl.float32)
    tmp101 = tl.load(in_ptr2 + tl.arange(0,1) +  (3))
    tl.static_assert(tmp101.dtype == tl.float32)
    tmp102 = tl.reshape(tmp101, [1 ])
    tl.static_assert(tmp102.dtype == tl.float32)
    tmp105 = tl.load(in_ptr0 + tl.arange(0,1) +  (4))
    tl.static_assert(tmp105.dtype == tl.float32)
    tmp106 = tl.reshape(tmp105, [1 ])
    tl.static_assert(tmp106.dtype == tl.float32)
    tmp107 = tl.load(in_ptr1 + tl.arange(0,1) +  (4))
    tl.static_assert(tmp107.dtype == tl.float32)
    tmp108 = tl.reshape(tmp107, [1 ])
    tl.static_assert(tmp108.dtype == tl.float32)
    tmp127 = tl.load(in_ptr2 + tl.arange(0,1) +  (4))
    tl.static_assert(tmp127.dtype == tl.float32)
    tmp128 = tl.reshape(tmp127, [1 ])
    tl.static_assert(tmp128.dtype == tl.float32)
    tmp4 = tl.full([], 0.0, tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp5 = triton_helpers.minimum(tmp4, tmp3)
    tl.static_assert(tmp5.dtype == tl.float32)
    tl.static_assert(tmp5.dtype == tl.float32)
    tmp6 = tl_math.abs(tmp3)
    tl.static_assert(tmp6.dtype == tl.float32)
    tl.static_assert(tmp6.dtype == tl.float32)
    tmp7 = -tmp6
    tl.static_assert(tmp7.dtype == tl.float32)
    tl.static_assert(tmp7.dtype == tl.float32)
    tmp8 = libdevice.exp(tmp7)
    tl.static_assert(tmp8.dtype == tl.float32)
    tl.static_assert(tmp8.dtype == tl.float32)
    tmp9 = libdevice.log1p(tmp8)
    tl.static_assert(tmp9.dtype == tl.float32)
    tl.static_assert(tmp9.dtype == tl.float32)
    tmp10 = tmp5 - tmp9
    tl.static_assert(tmp10.dtype == tl.float32)
    tl.static_assert(tmp10.dtype == tl.float32)
    tmp11 = tmp1 * tmp10
    tl.static_assert(tmp11.dtype == tl.float32)
    tl.static_assert(tmp11.dtype == tl.float32)
    tmp12 = tl.full([], 1.0, tl.float32)
    tl.static_assert(tmp12.dtype == tl.float32)
    tl.static_assert(tmp12.dtype == tl.float32)
    tmp13 = tmp12 - tmp1
    tl.static_assert(tmp13.dtype == tl.float32)
    tl.static_assert(tmp13.dtype == tl.float32)
    tmp14 = -tmp3
    tl.static_assert(tmp14.dtype == tl.float32)
    tl.static_assert(tmp14.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp15 = triton_helpers.minimum(tmp4, tmp14)
    tl.static_assert(tmp15.dtype == tl.float32)
    tl.static_assert(tmp15.dtype == tl.float32)
    tl.static_assert(tmp14.dtype == tl.float32)
    tmp16 = tl_math.abs(tmp14)
    tl.static_assert(tmp16.dtype == tl.float32)
    tl.static_assert(tmp16.dtype == tl.float32)
    tmp17 = -tmp16
    tl.static_assert(tmp17.dtype == tl.float32)
    tl.static_assert(tmp17.dtype == tl.float32)
    tmp18 = libdevice.exp(tmp17)
    tl.static_assert(tmp18.dtype == tl.float32)
    tl.static_assert(tmp18.dtype == tl.float32)
    tmp19 = libdevice.log1p(tmp18)
    tl.static_assert(tmp19.dtype == tl.float32)
    tl.static_assert(tmp19.dtype == tl.float32)
    tmp20 = tmp15 - tmp19
    tl.static_assert(tmp20.dtype == tl.float32)
    tl.static_assert(tmp20.dtype == tl.float32)
    tmp21 = tmp13 * tmp20
    tl.static_assert(tmp21.dtype == tl.float32)
    tl.static_assert(tmp21.dtype == tl.float32)
    tmp22 = tmp11 + tmp21
    tl.static_assert(tmp22.dtype == tl.float32)
    tl.static_assert(tmp22.dtype == tl.float32)
    tmp23 = -tmp22
    tl.static_assert(tmp23.dtype == tl.float32)
    tl.static_assert(tmp23.dtype == tl.float32)
    tmp26 = tmp23 * tmp25
    tl.static_assert(tmp26.dtype == tl.float32)
    tl.static_assert(tmp26.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp31 = triton_helpers.minimum(tmp4, tmp30)
    tl.static_assert(tmp31.dtype == tl.float32)
    tl.static_assert(tmp31.dtype == tl.float32)
    tmp32 = tl_math.abs(tmp30)
    tl.static_assert(tmp32.dtype == tl.float32)
    tl.static_assert(tmp32.dtype == tl.float32)
    tmp33 = -tmp32
    tl.static_assert(tmp33.dtype == tl.float32)
    tl.static_assert(tmp33.dtype == tl.float32)
    tmp34 = libdevice.exp(tmp33)
    tl.static_assert(tmp34.dtype == tl.float32)
    tl.static_assert(tmp34.dtype == tl.float32)
    tmp35 = libdevice.log1p(tmp34)
    tl.static_assert(tmp35.dtype == tl.float32)
    tl.static_assert(tmp35.dtype == tl.float32)
    tmp36 = tmp31 - tmp35
    tl.static_assert(tmp36.dtype == tl.float32)
    tl.static_assert(tmp36.dtype == tl.float32)
    tmp37 = tmp28 * tmp36
    tl.static_assert(tmp37.dtype == tl.float32)
    tl.static_assert(tmp37.dtype == tl.float32)
    tl.static_assert(tmp12.dtype == tl.float32)
    tmp38 = tmp12 - tmp28
    tl.static_assert(tmp38.dtype == tl.float32)
    tl.static_assert(tmp38.dtype == tl.float32)
    tmp39 = -tmp30
    tl.static_assert(tmp39.dtype == tl.float32)
    tl.static_assert(tmp39.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp40 = triton_helpers.minimum(tmp4, tmp39)
    tl.static_assert(tmp40.dtype == tl.float32)
    tl.static_assert(tmp40.dtype == tl.float32)
    tl.static_assert(tmp39.dtype == tl.float32)
    tmp41 = tl_math.abs(tmp39)
    tl.static_assert(tmp41.dtype == tl.float32)
    tl.static_assert(tmp41.dtype == tl.float32)
    tmp42 = -tmp41
    tl.static_assert(tmp42.dtype == tl.float32)
    tl.static_assert(tmp42.dtype == tl.float32)
    tmp43 = libdevice.exp(tmp42)
    tl.static_assert(tmp43.dtype == tl.float32)
    tl.static_assert(tmp43.dtype == tl.float32)
    tmp44 = libdevice.log1p(tmp43)
    tl.static_assert(tmp44.dtype == tl.float32)
    tl.static_assert(tmp44.dtype == tl.float32)
    tmp45 = tmp40 - tmp44
    tl.static_assert(tmp45.dtype == tl.float32)
    tl.static_assert(tmp45.dtype == tl.float32)
    tmp46 = tmp38 * tmp45
    tl.static_assert(tmp46.dtype == tl.float32)
    tl.static_assert(tmp46.dtype == tl.float32)
    tmp47 = tmp37 + tmp46
    tl.static_assert(tmp47.dtype == tl.float32)
    tl.static_assert(tmp47.dtype == tl.float32)
    tmp48 = -tmp47
    tl.static_assert(tmp48.dtype == tl.float32)
    tl.static_assert(tmp48.dtype == tl.float32)
    tmp51 = tmp48 * tmp50
    tl.static_assert(tmp51.dtype == tl.float32)
    tl.static_assert(tmp51.dtype == tl.float32)
    tmp52 = tmp26 + tmp51
    tl.static_assert(tmp52.dtype == tl.float32)
    tl.static_assert(tmp52.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp57 = triton_helpers.minimum(tmp4, tmp56)
    tl.static_assert(tmp57.dtype == tl.float32)
    tl.static_assert(tmp57.dtype == tl.float32)
    tmp58 = tl_math.abs(tmp56)
    tl.static_assert(tmp58.dtype == tl.float32)
    tl.static_assert(tmp58.dtype == tl.float32)
    tmp59 = -tmp58
    tl.static_assert(tmp59.dtype == tl.float32)
    tl.static_assert(tmp59.dtype == tl.float32)
    tmp60 = libdevice.exp(tmp59)
    tl.static_assert(tmp60.dtype == tl.float32)
    tl.static_assert(tmp60.dtype == tl.float32)
    tmp61 = libdevice.log1p(tmp60)
    tl.static_assert(tmp61.dtype == tl.float32)
    tl.static_assert(tmp61.dtype == tl.float32)
    tmp62 = tmp57 - tmp61
    tl.static_assert(tmp62.dtype == tl.float32)
    tl.static_assert(tmp62.dtype == tl.float32)
    tmp63 = tmp54 * tmp62
    tl.static_assert(tmp63.dtype == tl.float32)
    tl.static_assert(tmp63.dtype == tl.float32)
    tl.static_assert(tmp12.dtype == tl.float32)
    tmp64 = tmp12 - tmp54
    tl.static_assert(tmp64.dtype == tl.float32)
    tl.static_assert(tmp64.dtype == tl.float32)
    tmp65 = -tmp56
    tl.static_assert(tmp65.dtype == tl.float32)
    tl.static_assert(tmp65.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp66 = triton_helpers.minimum(tmp4, tmp65)
    tl.static_assert(tmp66.dtype == tl.float32)
    tl.static_assert(tmp66.dtype == tl.float32)
    tl.static_assert(tmp65.dtype == tl.float32)
    tmp67 = tl_math.abs(tmp65)
    tl.static_assert(tmp67.dtype == tl.float32)
    tl.static_assert(tmp67.dtype == tl.float32)
    tmp68 = -tmp67
    tl.static_assert(tmp68.dtype == tl.float32)
    tl.static_assert(tmp68.dtype == tl.float32)
    tmp69 = libdevice.exp(tmp68)
    tl.static_assert(tmp69.dtype == tl.float32)
    tl.static_assert(tmp69.dtype == tl.float32)
    tmp70 = libdevice.log1p(tmp69)
    tl.static_assert(tmp70.dtype == tl.float32)
    tl.static_assert(tmp70.dtype == tl.float32)
    tmp71 = tmp66 - tmp70
    tl.static_assert(tmp71.dtype == tl.float32)
    tl.static_assert(tmp71.dtype == tl.float32)
    tmp72 = tmp64 * tmp71
    tl.static_assert(tmp72.dtype == tl.float32)
    tl.static_assert(tmp72.dtype == tl.float32)
    tmp73 = tmp63 + tmp72
    tl.static_assert(tmp73.dtype == tl.float32)
    tl.static_assert(tmp73.dtype == tl.float32)
    tmp74 = -tmp73
    tl.static_assert(tmp74.dtype == tl.float32)
    tl.static_assert(tmp74.dtype == tl.float32)
    tmp77 = tmp74 * tmp76
    tl.static_assert(tmp77.dtype == tl.float32)
    tl.static_assert(tmp77.dtype == tl.float32)
    tmp78 = tmp52 + tmp77
    tl.static_assert(tmp78.dtype == tl.float32)
    tl.static_assert(tmp78.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp83 = triton_helpers.minimum(tmp4, tmp82)
    tl.static_assert(tmp83.dtype == tl.float32)
    tl.static_assert(tmp83.dtype == tl.float32)
    tmp84 = tl_math.abs(tmp82)
    tl.static_assert(tmp84.dtype == tl.float32)
    tl.static_assert(tmp84.dtype == tl.float32)
    tmp85 = -tmp84
    tl.static_assert(tmp85.dtype == tl.float32)
    tl.static_assert(tmp85.dtype == tl.float32)
    tmp86 = libdevice.exp(tmp85)
    tl.static_assert(tmp86.dtype == tl.float32)
    tl.static_assert(tmp86.dtype == tl.float32)
    tmp87 = libdevice.log1p(tmp86)
    tl.static_assert(tmp87.dtype == tl.float32)
    tl.static_assert(tmp87.dtype == tl.float32)
    tmp88 = tmp83 - tmp87
    tl.static_assert(tmp88.dtype == tl.float32)
    tl.static_assert(tmp88.dtype == tl.float32)
    tmp89 = tmp80 * tmp88
    tl.static_assert(tmp89.dtype == tl.float32)
    tl.static_assert(tmp89.dtype == tl.float32)
    tl.static_assert(tmp12.dtype == tl.float32)
    tmp90 = tmp12 - tmp80
    tl.static_assert(tmp90.dtype == tl.float32)
    tl.static_assert(tmp90.dtype == tl.float32)
    tmp91 = -tmp82
    tl.static_assert(tmp91.dtype == tl.float32)
    tl.static_assert(tmp91.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp92 = triton_helpers.minimum(tmp4, tmp91)
    tl.static_assert(tmp92.dtype == tl.float32)
    tl.static_assert(tmp92.dtype == tl.float32)
    tl.static_assert(tmp91.dtype == tl.float32)
    tmp93 = tl_math.abs(tmp91)
    tl.static_assert(tmp93.dtype == tl.float32)
    tl.static_assert(tmp93.dtype == tl.float32)
    tmp94 = -tmp93
    tl.static_assert(tmp94.dtype == tl.float32)
    tl.static_assert(tmp94.dtype == tl.float32)
    tmp95 = libdevice.exp(tmp94)
    tl.static_assert(tmp95.dtype == tl.float32)
    tl.static_assert(tmp95.dtype == tl.float32)
    tmp96 = libdevice.log1p(tmp95)
    tl.static_assert(tmp96.dtype == tl.float32)
    tl.static_assert(tmp96.dtype == tl.float32)
    tmp97 = tmp92 - tmp96
    tl.static_assert(tmp97.dtype == tl.float32)
    tl.static_assert(tmp97.dtype == tl.float32)
    tmp98 = tmp90 * tmp97
    tl.static_assert(tmp98.dtype == tl.float32)
    tl.static_assert(tmp98.dtype == tl.float32)
    tmp99 = tmp89 + tmp98
    tl.static_assert(tmp99.dtype == tl.float32)
    tl.static_assert(tmp99.dtype == tl.float32)
    tmp100 = -tmp99
    tl.static_assert(tmp100.dtype == tl.float32)
    tl.static_assert(tmp100.dtype == tl.float32)
    tmp103 = tmp100 * tmp102
    tl.static_assert(tmp103.dtype == tl.float32)
    tl.static_assert(tmp103.dtype == tl.float32)
    tmp104 = tmp78 + tmp103
    tl.static_assert(tmp104.dtype == tl.float32)
    tl.static_assert(tmp104.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp109 = triton_helpers.minimum(tmp4, tmp108)
    tl.static_assert(tmp109.dtype == tl.float32)
    tl.static_assert(tmp109.dtype == tl.float32)
    tmp110 = tl_math.abs(tmp108)
    tl.static_assert(tmp110.dtype == tl.float32)
    tl.static_assert(tmp110.dtype == tl.float32)
    tmp111 = -tmp110
    tl.static_assert(tmp111.dtype == tl.float32)
    tl.static_assert(tmp111.dtype == tl.float32)
    tmp112 = libdevice.exp(tmp111)
    tl.static_assert(tmp112.dtype == tl.float32)
    tl.static_assert(tmp112.dtype == tl.float32)
    tmp113 = libdevice.log1p(tmp112)
    tl.static_assert(tmp113.dtype == tl.float32)
    tl.static_assert(tmp113.dtype == tl.float32)
    tmp114 = tmp109 - tmp113
    tl.static_assert(tmp114.dtype == tl.float32)
    tl.static_assert(tmp114.dtype == tl.float32)
    tmp115 = tmp106 * tmp114
    tl.static_assert(tmp115.dtype == tl.float32)
    tl.static_assert(tmp115.dtype == tl.float32)
    tl.static_assert(tmp12.dtype == tl.float32)
    tmp116 = tmp12 - tmp106
    tl.static_assert(tmp116.dtype == tl.float32)
    tl.static_assert(tmp116.dtype == tl.float32)
    tmp117 = -tmp108
    tl.static_assert(tmp117.dtype == tl.float32)
    tl.static_assert(tmp117.dtype == tl.float32)
    tl.static_assert(tmp4.dtype == tl.float32)
    tmp118 = triton_helpers.minimum(tmp4, tmp117)
    tl.static_assert(tmp118.dtype == tl.float32)
    tl.static_assert(tmp118.dtype == tl.float32)
    tl.static_assert(tmp117.dtype == tl.float32)
    tmp119 = tl_math.abs(tmp117)
    tl.static_assert(tmp119.dtype == tl.float32)
    tl.static_assert(tmp119.dtype == tl.float32)
    tmp120 = -tmp119
    tl.static_assert(tmp120.dtype == tl.float32)
    tl.static_assert(tmp120.dtype == tl.float32)
    tmp121 = libdevice.exp(tmp120)
    tl.static_assert(tmp121.dtype == tl.float32)
    tl.static_assert(tmp121.dtype == tl.float32)
    tmp122 = libdevice.log1p(tmp121)
    tl.static_assert(tmp122.dtype == tl.float32)
    tl.static_assert(tmp122.dtype == tl.float32)
    tmp123 = tmp118 - tmp122
    tl.static_assert(tmp123.dtype == tl.float32)
    tl.static_assert(tmp123.dtype == tl.float32)
    tmp124 = tmp116 * tmp123
    tl.static_assert(tmp124.dtype == tl.float32)
    tl.static_assert(tmp124.dtype == tl.float32)
    tmp125 = tmp115 + tmp124
    tl.static_assert(tmp125.dtype == tl.float32)
    tl.static_assert(tmp125.dtype == tl.float32)
    tmp126 = -tmp125
    tl.static_assert(tmp126.dtype == tl.float32)
    tl.static_assert(tmp126.dtype == tl.float32)
    tmp129 = tmp126 * tmp128
    tl.static_assert(tmp129.dtype == tl.float32)
    tl.static_assert(tmp129.dtype == tl.float32)
    tmp130 = tmp104 + tmp129
    tl.static_assert(tmp130.dtype == tl.float32)
    tl.static_assert(tmp130.dtype == tl.float32)
    tmp131 = tl.full([], 0.2, tl.float32)
    tl.static_assert(tmp131.dtype == tl.float32)
    tl.static_assert(tmp131.dtype == tl.float32)
    tmp132 = tmp130 * tmp131
    tl.static_assert(tmp132.dtype == tl.float32)
    tl.static_assert(tmp132.dtype == tl.float32)
    tl.static_assert(tmp12.dtype == tl.float32)
    tmp133 = (tmp132 / tmp12)
    tl.static_assert(tmp133.dtype == tl.float32)
    tl.static_assert(tmp133.dtype == tl.float32)
    tl.store(in_out_ptr0 + (tl.arange(0,1)), tmp133, None)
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
            buf0 = empty_strided_npu((), (), torch.float32)
            buf1 = buf0; del buf0  # reuse
            # Topologically Sorted Source Nodes: [multilabel_soft_margin_loss], Original ATen: [aten.log_sigmoid_forward, aten.mul, aten.rsub, aten.neg, aten.add, aten.sum, aten.div, aten.mean]
            # [Provenance debug handles] triton_poi_fused_add_div_log_sigmoid_forward_me_0:1
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_log_sigmoid_forward_me_0.run(buf1, arg1_1, arg0_1, arg2_1, stream=raw_stream0)
            del arg0_1
            del arg1_1
            del arg2_1
        return (buf1, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((5, ), (1, ), device='npu:0', dtype=torch.float32)
    arg1_1 = rand_strided((5, ), (1, ), device='npu:0', dtype=torch.float32)
    arg2_1 = rand_strided((5, ), (1, ), device='npu:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='npu')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
