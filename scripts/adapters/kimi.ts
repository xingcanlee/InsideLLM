import { range, type Layer } from "../../src/domain/model.ts"
import type { Config, Check } from "../schema.ts"

export function kimi(c: Extract<Config, { model_type: "kimi_linear" }>, check: Check) {
  const a = c.linear_attn_config,
    dsa = c.dsa_config,
    count = c.num_hidden_layers
  // Kimi publishes one-based layer schedules. Translate exactly once.
  const schedule = [...a.kda_layers, ...a.full_attn_layers]
  check(
    schedule.length === count &&
      new Set(schedule).size === count &&
      schedule.every((i) => i >= 1 && i <= count),
    "invalid KDA / MLA partition",
  )
  const sparse = new Set(dsa?.dsa_layers)
  check(
    sparse.size === (dsa?.dsa_layers.length ?? 0) && [...sparse].every((i) => a.full_attn_layers.includes(i)),
    "invalid DSA schedule",
  )
  check(
    c.first_k_dense_replace < count && c.num_experts_per_token <= c.num_experts,
    "invalid expert configuration",
  )
  const layers = range(count).map((index): Layer => {
    const dense = index < c.first_k_dense_replace
    return {
      index,
      draft: false,
      attention: a.kda_layers.includes(index + 1) ? "KDA" : sparse.has(index + 1) ? "DSA" : "MLA",
      ratio: 0,
      kv: null,
      selection: null,
      candidates: null,
      memory: null,
      hash: false,
      experts: dense ? 0 : c.num_experts,
      top: dense ? 0 : c.num_experts_per_token,
      shared: dense ? 0 : c.num_shared_experts,
      intermediate: dense ? c.intermediate_size : c.moe_intermediate_size,
    }
  })
  return {
    layers,
    draft: [],
    streams: 1,
    iterations: 0,
    window: 0,
    width: c.qk_nope_head_dim + c.qk_rope_head_dim,
    rope: 0,
    vHead: c.v_head_dim,
    qRank: c.q_lora_rank,
    kvRank: c.kv_lora_rank,
    scale: c.routed_scaling_factor,
    router: c.moe_router_activation_func,
    indexHeads: dsa?.index_num_heads ?? 0,
    indexWidth: dsa?.index_head_dim ?? 0,
    budget: dsa?.index_topk ?? 0,
    linear: {
      keys: a.num_heads,
      values: a.num_heads,
      kWidth: a.head_dim,
      vWidth: a.head_dim,
      kernel: a.short_conv_kernel_size,
    },
    ffn: {
      latent: { width: c.routed_expert_hidden_size, preUpNorm: true },
      situ: { beta: c.activation_situ_beta, upBeta: c.activation_situ_linear_beta },
    },
    kimi: {
      block: c.attn_res_block_size,
      gateFloor: a.gate_lower_bound,
      extraKey: c.qk_rope_head_dim,
      indexNorm: dsa?.index_k_norm_type,
    },
    implementation: "models/kimi_k3/nvidia/model.py",
  }
}
