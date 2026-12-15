# ULP 容差问题分析与「按 ULP 自适应容差」方案

> **目的**：说明算子测试中大量「精度验证失败」实为**判定标准（容差）**与数据类型自身分辨率错配所致，而非算子缺陷；并给出一个**容差可随 ULP 自动变化**的方案，供修改测试容差参考。

---

## 1. 背景与问题现象

### 1.1 判定方式
测试对同一算子分别取

- **eager**：不编译（直接调用算子）的输出；
- **inductor**：`torch.compile` 编译后的输出；

用 `assert_close` 比较，**使用固定容差**（`rtol`/`atol`）：

| dtype | 现行容差 `rtol` / `atol` |
|---|---|
| float32 | 1e-5 |
| float16 | 1e-3 |
| bfloat16 | 5e-3 |

### 1.2 输入特征
泛化用例输入普遍为 **大幅值**：`randn * 2000`（各元素量级在 10³ 上下）。

### 1.3 现象
出现大量 `Precision verification failed`，但逐项检查发现：

- 差值都在**最低有效位（ULP）级别**，不涉及公式/形状错误；
- 大数值 + 低精度（bf16/fp16）时**必然**复现。

**典型实例（bfloat16，shape `(2,2)`）**

```
同一元素：  eager = 346      inductor = 352
差值        |346 - 352| = 6
允许容差    5e-3 × 346 + 5e-3 ≈ 1.73
结论        6 > 1.73  →  判失败
```

而这 6，只是 346 在 bfloat16 下**若干个 ULP**（bf16 在 ~346 处 1 ULP = 2，即 3 ULP），属于数值分辨率范畴，不是 bug。

---

## 2. 根因：容差与数据类型分辨率错配

### 2.1 什么是 ULP

**ULP（Unit in the Last Place）**：某种浮点格式在**当前数量级**下，相邻两个可表示数之间的最小间隔，即该格式在这一数量级上的“刻度”。

对规格化浮点数：

```text
ULP(x) = 2^( floor(log2|x|) ) * 2^(-nmant)
       = 2^( floor(log2|x|) - nmant )
```

其中 `nmant` 为该 dtype 的**尾数位数**：

| dtype | nmant | 机器精度 eps = 2^(-nmant) |
|---|---|---|
| bfloat16 | 7 | ≈ 7.8 × 10⁻³ |
| float16 | 10 | ≈ 9.8 × 10⁻⁴ |
| float32 | 23 | ≈ 1.19 × 10⁻⁷ |

#### ULP 的计算公式（推导）

把一个规格化二进制浮点数按 IEEE-754 写成科学计数法：

```text
x = (-1)^s × 1.m × 2^E
```

- `s`：符号位；`1.m`：有效数字（含隐含前导 1）；`E`：二进制指数（即数量级）；
- 令 `p` = **有效位数（含隐含 1）**、`nmant` = **尾数位数**，则 `p = nmant + 1`。

该数量级下，相邻两个可表示数之间的间隔（即 **1 ULP**）为：

```text
ULP(x) = 2^( E - (p - 1) ) = 2^( E - nmant )
```

而数量级指数 `E = floor(log2|x|)`，于是得到**直接可算的公式**：

```text
ULP(x) = 2^( floor(log2|x|) - nmant )
```

等价写法（用机器精度 `eps = 2^(-nmant)`）：

```text
ULP(x) = 2^floor(log2|x|) × eps
```

“两个数相差几个 ULP”（容差方案里会用到的量）：

```text
n_ulp(a, b) = |a - b| / ULP( max(|a|, |b|) )
```

数值示例（bfloat16，`nmant = 7`）：

| x | floor(log2 x) | ULP(x) = 2^(E − 7) |
|---|---|---|
| 346 | 8 | 2 |
| 512 | 9 | 4 |
| 2048 | 11 | 16 |
| 6880 | 12 | 32 |

**直观理解**：

- 数值越大，`ULP`（绝对间隔）**指数级变大**；
- 但 `ULP(x)/x` 近似为常数（量级 ≈ eps）。

即：**相对分辨率恒定，绝对间隔随数值放大**。

### 2.2 关键矛盾：测试容差 < 数据类型自身分辨率

任何一次舍入（CPU↔NPU 路径不同、中间结果存成低精度等）都可能让结果变化**至少 1 个 ULP**。问题是：**固定 `rtol` 能不能容下这 1 个 ULP？**

| dtype | 自身 eps（≈ 1 ULP 相对值） | 测试给定 rtol | 结论 |
|---|---|---|---|
| **bfloat16** | ≈ 7.8 × 10⁻³ | 5 × 10⁻³ | **rtol < eps**：`5e-3 / 7.8e-3 ≈ 0.64`，**连 1 个 ULP 都放不下**，合法差异必然超容差 |
| **float16** | ≈ 9.8 × 10⁻⁴ | 1 × 10⁻³ | rtol ≈ 1 ULP：只要 1~2 个 ULP 即失败 |
| float32 | ≈ 1.19 × 10⁻⁷ | 1 × 10⁻⁵ | 相对宽松（≈ 84 ULP）；但大 shape 多次累加仍可能超 |

> **一句话**：在 bf16/fp16 下，**「1 个 ULP 的差」天然就会超过固定 `rtol`**。所以失败是**判定标准**的问题，不是算子 bug。

### 2.3 ULP 随数值放大 vs 固定容差

以 bfloat16 为例，把「1 ULP 绝对差」与「固定容差 `5e-3 × x`」并列：

| 数值 x | bf16 的 1 ULP | 固定容差 5e-3 × x | 关系 |
|---|---|---|---|
| 346 | 2 | ≈ 1.73 | **1 ULP > 允许值** |
| 512 | 4 | ≈ 2.56 | **1 ULP > 允许值** |
| 2048 | 16 | ≈ 10.2 | **1 ULP > 允许值** |
| 6880 | 32 | ≈ 34.4 | 1 ULP 勉强通过 |

两条线都随数值增长，但固定容差斜率只相当于 **0.64 个 ULP**，始终追不上 1 个 ULP 的实际偏差。

---

## 3. 实测证据链（大数值用例的差异到底从哪来）

> 以 `_batch_norm_with_update_functional` 为例（bfloat16，`(2,2)`），run 时日志给出 `eager` 与 `inductor` 输出不一致，逐条验证：

1. **eager ≡ CPU**：实测 `|eager(NPU) - cpu| = 0.0`（逐位相同），且运行日志出现
   `npu_cpu_fallback: aten::_batch_norm_with_update is not currently supported on the NPU backend and will fall back to run on the CPU`。
   → **该算子 NPU 无 eager 实现，退回 CPU 计算**；测试里的 “eager 参考” 其实是 **CPU 结果**。

2. **CPU 侧把统计量舍入到输入 dtype 后再计算**：以 `mean`、`rstd` 两种方式手工重算输出，与 CPU 结果对比：

   | 重算方式 | 与 CPU 的最大差 |
   |---|---|
   | 统计量保留 f32（分解/inductor 的做法） | **16.0** |
   | 统计量先 `.to(bf16)` 再算（CPU 的做法） | **0.0** |

   例：f32 `rstd = 0.0002688172…`，舍入到 bf16 变成 `0.0002689362…`（约 0.04%），CPU 用的就是后者。

3. **inductor 侧**：走的是**未舍入的 f32 统计量**，且融合核自身还有归约舍入差异 → 最终与 CPU 差出**若干 ULP**。

**结论**：大数值用例的失败 = **跨设备/跨算法路径带来的若干 ULP 差异**，被**比数据类型分辨率还紧的固定容差**判成了失败。

---

## 4. 现行固定容差的缺陷

| 缺陷 | 说明 |
|---|---|
| `rtol` 与 dtype 的 ULP 不匹配 | bf16 只给 0.64 ULP、fp16 卡在 1 ULP，合法差异也判失败 |
| `atol` 固定 | 无法随数量级变化；大数值时相对 `rtol` 形同虚设，小数值时又不够 |
| 语义缺失 | `rtol/atol` 无法表达「允许几个 ULP」这一真正需要的判定语义 |
| 跨设备不友好 | eager 可能退 CPU、inductor 在 NPU，同设备比较的前提不成立，差异进一步放大 |

---

## 5. 方案：按 ULP 自适应容差

### 5.1 判定公式

把「允许 K 个 ULP」作为判定语义，阈值随数量级自适应：

```text
pass  ⇔  |a - b|  ≤  tol(x)

tol(x) = clamp( K * ULP(dtype, x) ,  atol_floor , +∞ )
ULP(dtype, x) = 2^( floor(log2|x|) - nmant_dtype )
x = max(|a|, |b|)
```

等价形式（按 ULP 个数判定，与上面完全等价）：

```text
pass  ⇔  n_ulp(a, b) = |a - b| / ULP(dtype, max(|a|,|b|))  ≤  K
```

- `K`：允许的 ULP 个数（默认建议 **4**；单步运算 2，多步/归约累积 4~8）。
- `atol_floor`：**近零兜底**（`x → 0` 时 `ULP → 0`，否则容差退化为 0；可取一个固定小量或 `K * ULP(finfo(dtype).tiny)`）。
- `x = max(|a|,|b|)`：取二者中较大的数量级，保证对称。

### 5.2 参考实现（PyTorch）

```python
import torch

def ulp_tol(a: torch.Tensor, b: torch.Tensor, k: int = 4, floor: float = 0.0):
    dtype = a.dtype
    x = torch.maximum(a.abs(), b.abs())
    e = torch.floor(torch.log2(x.clamp_min(torch.finfo(dtype).tiny)))
    # finfo.nmant: bfloat16=7, float16=10, float32=23
    ulp = torch.pow(2.0, e - torch.finfo(dtype).nmant)
    return torch.clamp(k * ulp, min=floor)

def close_by_ulp(a: torch.Tensor, b: torch.Tensor, k: int = 4, floor: float = 0.0) -> bool:
    dtype = a.dtype
    diff = (a.float() - b.float()).abs()
    tol = ulp_tol(a, b, k, floor)
    # 若 a/b 为整型等非浮点，回退到原有 rtol/atol 逻辑
    return bool((diff <= tol).all())
```

> 注：计算 `diff` 时用 `float()` 提升精度，避免在 bf16 下再引入舍入；`tol` 用原 dtype 的 `ULP` 计算即可。

### 5.3 参数建议

| 项 | 建议 | 理由 |
|---|---|---|
| `K` | 2 ~ 4（默认 4） | 一次运算约 1~2 ULP；含归约/多步累积取 4~8 |
| `atol_floor` | 固定小量（如 `4 * ULP(tiny)`） | 防 `x≈0` 时零容差 |
| `dtype` | 直接用被测输出的 dtype | ULP 由该 dtype 决定 |

### 5.4 折中/过渡做法（若暂不改断言实现）

不改断言逻辑时，至少把固定 `rtol` 提到 **≥ 1 ULP 的相对值**（即 ≥ eps），并保留 `atol` 兜底：

| dtype | 建议 `rtol` ≥ | 说明 |
|---|---|---|
| bfloat16 | 8 × 10⁻³（建议 2~4 × eps ≈ 1.6e-2 ~ 3.1e-2） | 让 1~4 个 ULP 可通过 |
| float16 | 1.25 × 10⁻³（建议 2~4 × eps ≈ 2e-3 ~ 3.9e-3） | 同上 |
| float32 | 保持 1e-5（已 ≈ 84 ULP） | 一般足够 |

---

## 6. 效果对比（同一批用例）

| 场景 | 现行（固定 rtol） | 自适应（K=4） |
|---|---|---|
| bf16：346 vs 352（差 6 = 3 ULP） | ❌ 失败 | ✅ 通过 |
| bf16：大数值 shape 的 1~3 ULP 偏差 | ❌ 失败 | ✅ 通过 |
| fp16：1~2 ULP 偏差 | ❌ 失败 | ✅ 通过 |
| 真实公式/形状错误（差值 ≫ K ULP） | ✅ 仍失败 | ✅ 仍失败 |

> 关键：ULP 自适应只放宽「分辨率级」差异，**不会放过真正的逻辑错误**（后者的偏差远大于 K 个 ULP）。

---

## 7. 结论与建议

1. 当前大量「精度验证失败」是 **容差 < 数据类型分辨率** 造成的**误判**：bf16 的 `rtol` 只有 0.64 ULP、fp16≈1 ULP。
2. 失败的数值差异来自**跨算法/跨设备路径的若干 ULP 舍入**（如算子 NPU 不支持而退 CPU），非算子缺陷。
3. 建议改用 **按 ULP 自适应的容差**：`tol = clamp(K * ULP(dtype, x), atol_floor, ∞)`，`K` 默认 4，`x = max(|a|,|b|)`，近零用 `atol_floor` 兜底。
4. 过渡期若不便改断言：把 `rtol` 提到 ≥ 1 ULP（bf16 ≥ 8e-3、fp16 ≥ 1.25e-3），保留 `atol`。
5. 对**跨设备比较**（eager 退 CPU vs inductor 在 NPU）建议单列规则或标注为已知问题，避免与同设备精度核对混淆。

---

## 附录：dtype 参数速查

| dtype | 尾数位 nmant | eps = 2^(-nmant) | 建议 K | 建议 rtol(过渡) |
|---|---|---|---|---|
| bfloat16 | 7 | 7.8 × 10⁻³ | 4 | ≥ 8 × 10⁻³ |
| float16 | 10 | 9.8 × 10⁻⁴ | 4 | ≥ 1.25 × 10⁻³ |
| float32 | 23 | 1.19 × 10⁻⁷ | 2 | ≥ 1 × 10⁻⁵（保持） |
