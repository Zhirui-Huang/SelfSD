# Quantized Speculative Decoding on SparseSpec

## 1. 核心思想

在现有 SparseSpec 框架基础上引入量化加速：

- **Draft 阶段**：使用 **A4W4 量化** (activation 4-bit + weight 4-bit) 的线性层替代 FP16 线性层，配合已有的 sparse attention，进一步降低 draft 阶段的计算量和显存带宽消耗。
- **Verify 阶段**：使用 **W4 量化权重 + 残差权重 (residual weights)** 恢复为等价的 full-precision 权重进行计算，输入保持高精度 (FP16/BF16)，确保验证结果的精度与原始模型一致。

权重分解关系：

$$W_{\text{full}} = W_{\text{q4}} + W_{\text{residual}}$$

其中 $W_{\text{q4}}$ 是 INT4 量化后的权重（dequantize 回 FP16），$W_{\text{residual}} = W_{\text{full}} - \text{dequant}(W_{\text{q4}})$ 是残差。

## 2. 现有代码结构分析

### 2.1 需要修改的 Linear 层

当前模型 (`serve/model/model.py`) 中包含以下线性层：

| 模块 | 层 | 合并后 | 形状 (以 Llama-3-8B 为例) |
|------|-----|--------|--------------------------|
| `Attention` | `q_proj`, `k_proj`, `v_proj` | `wqkv` | `[dim, (nq+2nkv)*hd]` |
| `Attention` | `o_proj` | - | `[nq*hd, dim]` |
| `FeedForward` | `gate_proj`, `up_proj` | `w12` | `[dim, 2*intermediate]` |
| `FeedForward` | `down_proj` | - | `[intermediate, dim]` |
| `Transformer` | `lm_head` | - | `[dim, vocab_size]` |

**需要量化的目标**：所有 TransformerBlock 内的线性层（`wqkv`, `o_proj`, `w12`, `down_proj`）。`embed_tokens` 和 `lm_head` 保持 FP16 不量化（精度敏感 + 计算占比小）。

### 2.2 当前 Draft/Verify 共享权重机制

现有系统中，draft 和 verify 阶段**使用完全相同的模型权重**，仅在 attention 层通过 `request_type` 路由到不同的 KV cache 索引（sparse vs. dense）。一次 forward 调用中混合处理 DRAFT 和 VERIFY 请求。

### 2.3 关键约束

1. **CUDA Graph**：模型使用 `CUDAGraphModelWrapper` 预先 capture 了不同 batch size 的 graph。量化后的线性计算需兼容 CUDA Graph capture。
2. **权重合并 (merge)**：`Attention.merge()` 将 QKV 合为 `wqkv`，`FeedForward.merge()` 将 gate+up 合为 `w12`。量化需在 merge 之后应用。
3. **Tensor Parallelism**：`tp.py` 中的 `apply_tp_linear_*` 对权重进行 column/row-wise 分片。量化需在 TP 分片之后应用（对分片后的小权重量化）。
4. **同一 batch 混合状态**：当前 batch 中可能同时存在 DRAFT 和 VERIFY 请求，二者共享一次 forward 调用。量化方案需要能区分执行路径。

## 3. 修改方案

### 3.1 架构概览

```
加载 FP16 权重 → TP 分片 → merge(wqkv, w12) → 量化分解
                                                    │
                                    ┌───────────────┴───────────────┐
                                    │                               │
                              W_q4 (INT4)                    W_residual (FP16)
                              + scales/zeros                 = W_full - dequant(W_q4)
                                    │                               │
                                    ▼                               ▼
                          Draft Forward                     Verify Forward
                          (A4W4 GEMM)                    (W4+residual → FP16 GEMM)
```

### 3.2 新增模块：`QuantizedLinear`

**文件**：`serve/model/quantize.py` (新增)

```python
import torch
import torch.nn as nn

class QuantizedLinear(nn.Module):
    """
    将一个 FP16 nn.Linear 分解为 INT4 量化权重 + FP16 残差权重。
    
    Draft 模式 (mode='draft'):  y = A4W4_GEMM(quant(x), W_q4)
    Verify 模式 (mode='verify'): y = x @ (dequant(W_q4) + W_residual).T
                                   = x @ W_full.T
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 128,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        
        num_groups = (in_features + group_size - 1) // group_size
        
        # INT4 量化权重 (packed: 2 个 int4 合入 1 个 int8)
        self.weight_q4 = nn.Parameter(
            torch.empty(out_features, in_features // 2, dtype=torch.uint8, device=device),
            requires_grad=False,
        )
        # Per-group scales & zeros (FP16)
        self.scales = nn.Parameter(
            torch.empty(out_features, num_groups, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.zeros = nn.Parameter(
            torch.empty(out_features, num_groups, dtype=dtype, device=device),
            requires_grad=False,
        )
        
        # 残差权重 (FP16, 仅 verify 阶段使用)
        self.weight_residual = nn.Parameter(
            torch.empty(out_features, in_features, dtype=dtype, device=device),
            requires_grad=False,
        )
        
        # Bias
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, dtype=dtype, device=device),
                requires_grad=False,
            )
        else:
            self.bias = None
        
        # 运行时模式
        self._mode = "draft"  # 'draft' | 'verify'
    
    @staticmethod
    def from_linear(linear: nn.Linear, group_size: int = 128) -> "QuantizedLinear":
        """从一个已有的 FP16 nn.Linear 构造 QuantizedLinear。"""
        ql = QuantizedLinear(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            group_size=group_size,
            dtype=linear.weight.dtype,
            device=str(linear.weight.device),
        )
        
        # Step 1: 对 FP16 权重做 per-group symmetric/asymmetric INT4 量化
        W_full = linear.weight.data  # [out_features, in_features], FP16
        W_q4_packed, scales, zeros = _quantize_weight_int4(W_full, group_size)
        
        # Step 2: 计算残差 = W_full - dequant(W_q4)
        W_dequant = _dequantize_weight_int4(W_q4_packed, scales, zeros, 
                                             linear.out_features, linear.in_features, group_size)
        W_residual = W_full - W_dequant
        
        # Step 3: 存储
        ql.weight_q4.data.copy_(W_q4_packed)
        ql.scales.data.copy_(scales)
        ql.zeros.data.copy_(zeros)
        ql.weight_residual.data.copy_(W_residual)
        
        if linear.bias is not None:
            ql.bias.data.copy_(linear.bias.data)
        
        return ql
    
    def set_mode(self, mode: str):
        assert mode in ("draft", "verify")
        self._mode = mode
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._mode == "draft":
            return self._forward_draft(x)
        else:
            return self._forward_verify(x)
    
    def _forward_draft(self, x: torch.Tensor) -> torch.Tensor:
        """
        A4W4: 对 activation x 做动态 INT4 量化，然后与 W_q4 做 INT4 GEMM。
        使用 cutlass/marlin 等高效 W4A4 kernel。
        """
        # 方案 A: 使用 torchao / cutlass INT4 GEMM
        # 方案 B: 如果无合适 kernel, fallback 到 W4A16
        #         y = x @ dequant(W_q4).T  (weight-only quantization)
        
        # === Fallback 实现 (W4A16, 保证正确性) ===
        W_dequant = _dequantize_weight_int4(
            self.weight_q4, self.scales, self.zeros,
            self.out_features, self.in_features, self.group_size,
        )
        y = torch.nn.functional.linear(x, W_dequant, self.bias)
        return y
    
    def _forward_verify(self, x: torch.Tensor) -> torch.Tensor:
        """
        使用 W_q4 + W_residual 恢复 full-precision 权重，输入保持高精度。
        等价于 y = x @ W_full.T
        """
        W_dequant = _dequantize_weight_int4(
            self.weight_q4, self.scales, self.zeros,
            self.out_features, self.in_features, self.group_size,
        )
        W_full = W_dequant + self.weight_residual
        y = torch.nn.functional.linear(x, W_full, self.bias)
        return y


def _quantize_weight_int4(W: torch.Tensor, group_size: int):
    """
    对权重矩阵做 per-group asymmetric INT4 量化。
    W: [out_features, in_features], FP16
    返回: (W_packed, scales, zeros)
    """
    out_features, in_features = W.shape
    assert in_features % group_size == 0, \
        f"in_features={in_features} must be divisible by group_size={group_size}"
    
    num_groups = in_features // group_size
    W_grouped = W.reshape(out_features, num_groups, group_size)
    
    # Per-group min/max
    w_min = W_grouped.amin(dim=-1)  # [out, num_groups]
    w_max = W_grouped.amax(dim=-1)  # [out, num_groups]
    
    # Asymmetric quantization: map [min, max] → [0, 15]
    scales = (w_max - w_min) / 15.0
    scales = scales.clamp(min=1e-8)
    zeros = w_min
    
    # Quantize
    W_int = ((W_grouped - zeros.unsqueeze(-1)) / scales.unsqueeze(-1))
    W_int = W_int.round().clamp(0, 15).to(torch.uint8)
    
    # Pack two INT4 into one uint8
    W_int_flat = W_int.reshape(out_features, in_features)
    W_packed = (W_int_flat[:, 0::2] << 4) | W_int_flat[:, 1::2]
    
    return W_packed, scales.to(W.dtype), zeros.to(W.dtype)


def _dequantize_weight_int4(
    W_packed: torch.Tensor, 
    scales: torch.Tensor, 
    zeros: torch.Tensor,
    out_features: int,
    in_features: int,
    group_size: int,
) -> torch.Tensor:
    """
    将 packed INT4 权重反量化回 FP16。
    """
    # Unpack
    high = (W_packed >> 4).to(torch.uint8)
    low = (W_packed & 0x0F).to(torch.uint8)
    W_int = torch.stack([high, low], dim=-1).reshape(out_features, in_features)
    
    # Dequantize per group
    num_groups = in_features // group_size
    W_grouped = W_int.reshape(out_features, num_groups, group_size).float()
    W_dequant = W_grouped * scales.unsqueeze(-1).float() + zeros.unsqueeze(-1).float()
    
    return W_dequant.reshape(out_features, in_features).to(scales.dtype)
```

### 3.3 修改 `Transformer` 和 `TransformerBlock`：增加 mode 切换

**文件**：`serve/model/model.py`

#### 3.3.1 `Transformer` 增加 `set_mode()` 方法

```python
class Transformer(nn.Module):
    # ... 现有代码 ...
    
    def set_mode(self, mode: str):
        """切换所有量化层的执行模式 ('draft' 或 'verify')"""
        for block in self.layers:
            block.set_mode(mode)
    
    def quantize_weights(self, group_size: int = 128):
        """
        将所有 TransformerBlock 中的 Linear 层替换为 QuantizedLinear。
        在 TP 分片 + merge 之后调用。
        """
        from serve.model.quantize import QuantizedLinear
        for block in self.layers:
            block.quantize_weights(group_size)
        torch.cuda.empty_cache()
```

#### 3.3.2 `TransformerBlock` 增加量化支持

```python
class TransformerBlock(nn.Module):
    # ... 现有代码 ...
    
    def set_mode(self, mode: str):
        self.self_attn.set_mode(mode)
        self.mlp.set_mode(mode)
    
    def quantize_weights(self, group_size: int = 128):
        self.self_attn.quantize_weights(group_size)
        self.mlp.quantize_weights(group_size)
```

#### 3.3.3 `Attention` 增加量化支持

```python
class Attention(nn.Module):
    # ... 现有代码 ...
    
    def set_mode(self, mode: str):
        if hasattr(self, 'wqkv') and hasattr(self.wqkv, 'set_mode'):
            self.wqkv.set_mode(mode)
        if hasattr(self.o_proj, 'set_mode'):
            self.o_proj.set_mode(mode)
    
    def quantize_weights(self, group_size: int = 128):
        from serve.model.quantize import QuantizedLinear
        if hasattr(self, 'wqkv'):
            self.wqkv = QuantizedLinear.from_linear(self.wqkv, group_size)
        else:
            self.q_proj = QuantizedLinear.from_linear(self.q_proj, group_size)
            self.k_proj = QuantizedLinear.from_linear(self.k_proj, group_size)
            self.v_proj = QuantizedLinear.from_linear(self.v_proj, group_size)
        self.o_proj = QuantizedLinear.from_linear(self.o_proj, group_size)
```

#### 3.3.4 `FeedForward` 增加量化支持

```python
class FeedForward(nn.Module):
    # ... 现有代码 ...
    
    def set_mode(self, mode: str):
        if hasattr(self, 'w12') and hasattr(self.w12, 'set_mode'):
            self.w12.set_mode(mode)
        if hasattr(self.down_proj, 'set_mode'):
            self.down_proj.set_mode(mode)
    
    def quantize_weights(self, group_size: int = 128):
        from serve.model.quantize import QuantizedLinear
        if hasattr(self, 'w12'):
            self.w12 = QuantizedLinear.from_linear(self.w12, group_size)
        else:
            self.gate_proj = QuantizedLinear.from_linear(self.gate_proj, group_size)
            self.up_proj = QuantizedLinear.from_linear(self.up_proj, group_size)
        self.down_proj = QuantizedLinear.from_linear(self.down_proj, group_size)
```

### 3.4 修改 `SpecScheduler`：在 Draft/Verify 切换时设置 mode

**文件**：`serve/scheduler/spec_scheduler.py`

由于同一个 batch 中可能同时存在 DRAFT 和 VERIFY 请求，需要将**混合 batch 拆分为两次 forward 调用**，或者采用统一处理策略。

#### 方案 A：拆分 Forward（推荐，实现简单）

修改 `BaseScheduler.run()` 中的 forward 逻辑，将一个 batch 拆分为 draft batch 和 verify batch，分别执行 forward：

```python
# scheduler.py run() 中的 forward 部分

# 检查当前 batch 是否有混合状态
has_draft = any(r.status == Request.ReqExecType.DRAFT for r in self.active_requests)
has_verify = any(r.status == Request.ReqExecType.VERIFY for r in self.active_requests)

if has_draft and has_verify:
    # 混合 batch: 需要分两次执行
    # 1) Draft forward (量化模式)
    self.model.model.set_mode("draft")
    draft_logits = self.model(draft_inputs)
    
    # 2) Verify forward (全精度模式)  
    self.model.model.set_mode("verify")
    verify_logits = self.model(verify_inputs)
    
    # 合并结果
    gen_logits = merge(draft_logits, verify_logits)
else:
    # 纯 draft 或纯 verify/normal batch
    mode = "draft" if has_draft else "verify"
    self.model.model.set_mode(mode)
    gen_logits = self.model(inputs)
```

#### 方案 B：Per-Token Mode（高级，需要自定义 kernel）

在 `QuantizedLinear.forward()` 中，接收一个 per-token 的 `mode_mask` tensor，不同 token 走不同计算路径。这需要自定义 CUDA kernel 支持 mixed-precision GEMM，实现复杂度较高。

**推荐方案 A**，原因：
1. SparseSpec 的 batch scheduler 已经有交错调度，纯 draft batch 和纯 verify batch 出现的频率很高
2. 在 `staggered scheduling` 策略下，verify 请求只占 batch 的一小部分，拆分开销可控
3. 实现简单，不需要自定义 CUDA kernel

### 3.5 修改 `run.py`：初始化量化

**文件**：`serve/run.py`

在模型加载 → TP 分片 → merge 之后，调用量化：

```python
# run.py: run_inference() 中

# 现有流程
model = Transformer.from_pretrained(...)
# ... TP sharding ...
# ... merge weights ...

# 新增：量化分解
if args.enable_quantized_sd:
    model.quantize_weights(group_size=args.quant_group_size)
    logger.info("Quantized weights with residual decomposition")

# 继续现有流程
kv_pool = KVPool(...)
model.attach_kv_pool(kv_pool)
# ... CUDA graph capture ...
```

### 3.6 修改 CUDA Graph Capture

**文件**：`serve/model/graph_model.py`

CUDA Graph 需要为 draft mode 和 verify mode 分别 capture（因为计算路径不同）：

```python
class CUDAGraphModelWrapper:
    def capture(self, captured_args):
        # 原有逻辑修改为:
        for mode in ["draft", "verify"]:
            self.model.set_mode(mode)
            for batch_size in captured_args:
                # capture graph for this (mode, batch_size)
                runner = _CUDAGraphModelRunner(self.model)
                runner.capture(batch_size, ...)
                self.graph_runners[(mode, batch_size)] = runner
    
    def forward(self, mode: str, **kwargs):
        self.model.set_mode(mode)
        # dispatch to correct graph runner
        runner = self.graph_runners.get((mode, batch_size))
        ...
```

### 3.7 显存分析

以 Llama-3-8B (FP16) 为例，每层的 Linear 参数量：

| 层 | 参数量 | FP16 大小 |
|----|--------|-----------|
| wqkv | 4096 × (4096+1024+1024) = 25.2M | 48 MB |
| o_proj | 4096 × 4096 = 16.8M | 32 MB |
| w12 | 4096 × 28672 = 117.4M | 224 MB |
| down_proj | 14336 × 4096 = 58.7M | 112 MB |
| **每层合计** | 218.1M | **416 MB** |
| **32 层合计** | 6.98B | **13.3 GB** |

量化后显存占用：

| 组件 | 大小 | 说明 |
|------|------|------|
| $W_{\text{q4}}$ (INT4 packed) | 13.3 / 4 ≈ **3.3 GB** | 原权重的 1/4 |
| scales + zeros (FP16, group=128) | ~0.1 GB | 每 128 个元素一组 |
| $W_{\text{residual}}$ (FP16) | **13.3 GB** | 与原始权重同等大小 |
| **总计** | **~16.7 GB** | 原 13.3 GB 的 1.26× |

**显存开销增加约 26%**（主要是残差权重）。可通过以下策略优化：

1. **残差权重 CPU offload**：verify 时 on-demand 加载到 GPU（牺牲延迟换显存）
2. **残差低秩近似**：用 LoRA-style 低秩分解存储 $W_{\text{residual}} \approx AB$，减少显存到 ~1-2 GB
3. **只保留 critical 层的残差**：前几层和最后几层保留残差，中间层只用 W4

## 4. 执行流程

```
╔════════════════════════════════════════════════════════════╗
║  Initialization                                            ║
╠════════════════════════════════════════════════════════════╣
║  1. load FP16 weights                                      ║
║  2. TP sharding (apply_tp_linear_*)                        ║
║  3. merge (wqkv, w12)                                      ║
║  4. quantize_weights():                                    ║
║     for each Linear in TransformerBlocks:                  ║
║       W_q4, scales, zeros = quantize_int4(W_full)          ║
║       W_residual = W_full - dequant(W_q4)                  ║
║       replace Linear → QuantizedLinear                     ║
║  5. capture CUDA graphs (draft mode + verify mode)         ║
╚════════════════════════════════════════════════════════════╝

╔════════════════════════════════════════════════════════════╗
║  Runtime: SpecScheduler Loop                               ║
╠════════════════════════════════════════════════════════════╣
║                                                            ║
║  ┌─ DRAFT requests ──────────────────────────────────────┐ ║
║  │  model.set_mode("draft")                              │ ║
║  │  Linear 层走 A4W4 路径:                                │ ║
║  │    y = W4A4_GEMM(quant(x), W_q4)                     │ ║
║  │  Attention 走 sparse (PillarAttn, flatten_indices)    │ ║
║  │  → 低精度 + 稀疏 attention, 极速生成 draft tokens       │ ║
║  └───────────────────────────────────────────────────────┘ ║
║                        │                                   ║
║                        ▼                                   ║
║  ┌─ VERIFY requests ─────────────────────────────────────┐ ║
║  │  model.set_mode("verify")                             │ ║
║  │  Linear 层走 full-precision 路径:                      │ ║
║  │    W_full = dequant(W_q4) + W_residual                │ ║
║  │    y = x @ W_full.T         (FP16 input, FP16 weight) │ ║
║  │  Attention 走 dense (full kv_indices)                  │ ║
║  │  → 全精度 + 密集 attention, 验证 draft tokens           │ ║
║  └───────────────────────────────────────────────────────┘ ║
║                        │                                   ║
║                        ▼                                   ║
║  ┌─ Rejection Sampling ─────────────────────────────────┐  ║
║  │  compare draft_probs (A4W4) vs target_probs (FP16)   │  ║
║  │  accept/reject draft tokens                          │  ║
║  │  update selected_indices (top-k)                      │  ║
║  └──────────────────────────────────────────────────────┘  ║
╚════════════════════════════════════════════════════════════╝
```

## 5. 需修改的文件清单

| 文件 | 修改内容 |
|------|----------|
| `serve/model/quantize.py` | **新增**。`QuantizedLinear` 类、INT4 量化/反量化函数 |
| `serve/model/model.py` | `Transformer`/`TransformerBlock`/`Attention`/`FeedForward` 增加 `set_mode()` 和 `quantize_weights()` |
| `serve/scheduler/spec_scheduler.py` | `prepare_forward_inputs()` 拆分 draft/verify batch；forward 前调用 `set_mode()` |
| `serve/scheduler/scheduler.py` | `run()` 循环中增加 mode 切换逻辑 |
| `serve/model/graph_model.py` | CUDA Graph capture 分 draft/verify 两组；`forward()` dispatch 需考虑 mode |
| `serve/run.py` | 增加量化初始化步骤和命令行参数 |
| `serve/distribute/tp.py` | 确保量化层的 TP 分片兼容性（scales/zeros 同步分片） |

## 6. 实现优先级与风险

### Phase 1: 基础功能 (W4A16)
- 实现 `QuantizedLinear` 的 W4A16 fallback（dequant→FP16 GEMM）
- 实现权重分解和残差计算
- 修改 scheduler 支持 mode 切换
- **验证目标**：verify 阶段数值精度等价于 FP16

### Phase 2: 加速 (W4A4)
- 集成 cutlass/marlin 的 W4A4 GEMM kernel
- 实现 activation 动态 INT4 量化
- 性能 benchmark

### Phase 3: 优化
- 残差权重 CPU offloading / 低秩近似
- CUDA Graph 双 mode capture
- 与 PillarAttn sparse attention 联合调优

### 风险点

1. **Acceptance rate 下降**：A4W4 draft 的概率分布与 FP16 verify 差距可能导致接受率显著下降，需要实验验证 A4W4 vs W4A16 vs W8A8 的 tradeoff
2. **CUDA Graph 显存翻倍**：draft + verify 两组 graph 的显存开销需要评估
3. **verify 延迟增加**：`dequant(W_q4) + W_residual` 的额外计算可能抵消部分收益，可以考虑预计算缓存 $W_{\text{full}}$
4. **混合 batch 拆分开销**：拆分 forward 导致 GEMM batch size 减小，可能影响 GPU 利用率
