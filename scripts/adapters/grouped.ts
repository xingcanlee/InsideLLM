import { range, type Layer } from "../../src/domain/model.ts"
import type { Config, Check } from "../schema.ts"

type GroupedConfig = Exclude<Config, { q_lora_rank: number } | { model_type: "hy_v3" }>
export function grouped(c: GroupedConfig, check: Check) {
  const count = c.num_hidden_layers
  const hybrid = "linear_key_head_dim" in c ? c : null
  const schedule =
    hybrid?.layer_types ??
    (c.model_type === "qwen3_next"
      ? range(count).map((i) =>
          (i + 1) % c.full_attention_interval === 0 ? "full_attention" : "linear_attention",
        )
      : undefined)
  const q4 = "hc_count" in c ? c : null
  const m3 = c.model_type === "minimax_m3_vl" ? c : null
  const sparse = m3?.sparse_attention_config
  if (q4) {
    check(
      q4.ple_layer_ids.every((i) => i <= count) && new Set(q4.ple_layer_ids).size === q4.ple_layer_ids.length,
      "invalid PLE layers",
    )
    check(q4.indexer_budget % q4.indexer_compress_ratio === 0, "incomplete index budget")
  }
  if (m3 && sparse) {
    check(
      [m3.moe_layer_freq, sparse.sparse_attention_freq, sparse.sparse_disable_index_value].every(
        (s) => s.length === count,
      ),
      "invalid MSA schedule",
    )
    check(
      sparse.sparse_attention_freq.every(
        (enabled, i) => !enabled || sparse.sparse_disable_index_value[i] === 1,
      ),
      "unsupported sparse value projection",
    )
    check(m3.intermediate_size === m3.shared_intermediate_size, "shared expert width")
  }
  if (hybrid) {
    check(schedule?.length === count, "layer types length")
    if ("shared_expert_intermediate_size" in hybrid)
      check(hybrid.shared_expert_intermediate_size === hybrid.moe_intermediate_size, "shared width")
  }
  const glm = c.model_type === "glm4_moe" ? c : null
  const mini = c.model_type === "minimax_m2" ? c : null
  const denseCount = glm?.first_k_dense_replace ?? 0
  const experts =
    m3?.num_local_experts ??
    glm?.n_routed_experts ??
    mini?.num_local_experts ??
    ("num_experts" in c ? c.num_experts : 0)
  const shared =
    m3?.n_shared_experts ??
    glm?.n_shared_experts ??
    (hybrid && "shared_expert_intermediate_size" in hybrid ? 1 : 0)
  const width = "moe_intermediate_size" in c ? c.moe_intermediate_size : c.intermediate_size
  const denseWidth = m3?.dense_intermediate_size ?? ("intermediate_size" in c ? c.intermediate_size : width)
  const rope = hybrid
    ? hybrid.head_dim * (hybrid.partial_rotary_factor ?? hybrid.rope_parameters?.partial_rotary_factor ?? 1)
    : (m3?.rotary_dim ?? mini?.rotary_dim ?? (glm ? glm.partial_rotary_factor * c.head_dim : 0))
  check(Number.isInteger(rope) && rope <= c.head_dim && rope % 2 === 0, "invalid rotary width")
  check(denseCount <= count, "invalid dense prefix")
  if (mini) check(mini.attn_type_list.length >= count, "missing attention schedule")
  const implementation = {
    minimax_m3_vl: "models/minimax_m3/nvidia/model.py#L730-L1040",
    qwen3_next: "qwen3_next.py#L298-L505",
    qwen3_5_text: "qwen3_5.py#L126-L200",
    qwen4_exp_text: "models/qwen4_exp/nvidia/model.py#L199-L375",
    qwen4_moe_text: "models/qwen4_exp/nvidia/model.py#L199-L375",
    minimax_m2: "minimax_m2.py#L70-L320",
    glm4_moe: "glm4_moe.py#L81-L405",
    qwen3: "qwen3.py#L133-L315",
    qwen3_moe: "qwen3_moe.py#L251-L435",
    qwen3_5_moe_text: "qwen3_5.py#L126-L200",
  }[c.model_type]

  const top = "num_experts_per_tok" in c ? c.num_experts_per_tok : 0
  check(top <= experts, "invalid expert selection")
  const dense = (i: number) => i < denseCount || m3?.moe_layer_freq[i] === 0
  return {
    width: c.head_dim,
    qRank: 0,
    kvRank: 0,
    rope,
    implementation: q4 || m3 ? implementation : "model_executor/models/" + implementation,
    ffn: hybrid && shared ? { gatedShared: true } : undefined,
    swigluOai: m3 ? { limit: m3.swiglu_limit, alpha: m3.swiglu_alpha } : undefined,
    blockSize: q4?.indexer_compress_ratio ?? sparse?.sparse_block_size,
    gated: q4
      ? {
          rank: q4.hc_lowrank,
          indexKV: q4.indexer_kv_heads,
          pleWidth: q4.ple_embed_dim,
          kernel: q4.ple_conv_kernel_size,
          heads: q4.heads_per_ngram,
          max: q4.ngram_size,
          vocab: q4.ngram_vocab_size_base,
        }
      : undefined,
    router: glm || mini || m3 ? ("sigmoid" as const) : ("softmax" as const),
    qkvBias: glm?.attention_bias,
    qkNorm: mini ? ("layer" as const) : glm && !glm.use_qk_norm ? ("none" as const) : ("head" as const),
    vHead: 0,
    streams: q4?.hc_count ?? 1,
    iterations: 0,
    window: 0,
    budget: q4?.indexer_budget ?? sparse?.sparse_topk_blocks ?? 0,
    indexWidth: q4?.indexer_head_dim ?? sparse?.sparse_index_dim ?? 0,
    indexHeads: q4?.indexer_n_heads ?? sparse?.sparse_num_index_heads ?? 0,
    scale: m3?.routed_scaling_factor ?? glm?.routed_scaling_factor ?? 1,
    linear: hybrid
      ? {
          keys: hybrid.linear_num_key_heads,
          values: hybrid.linear_num_value_heads,
          kWidth: hybrid.linear_key_head_dim,
          vWidth: hybrid.linear_value_head_dim,
          kernel: hybrid.linear_conv_kernel_dim,
        }
      : undefined,
    layers: range(count).map((index): Layer => ({
      index,
      draft: false,
      attention:
        schedule?.[index] === "linear_attention"
          ? "GDN"
          : q4
            ? "QSA"
            : sparse?.sparse_attention_freq[index]
              ? "MSA"
              : "GQA",
      ple: q4?.ple_layer_ids.includes(index + 1),
      ratio: 0,
      kv: null,
      selection: null,
      candidates: null,
      memory: null,
      experts: dense(index) ? 0 : experts,
      top: dense(index) ? 0 : top,
      shared: dense(index) ? 0 : shared,
      hash: false,
      intermediate: !experts || dense(index) ? denseWidth : width,
    })),
    draft: [],
  }
}
