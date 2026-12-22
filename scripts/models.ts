import { z } from "zod"
import { range, type Layer, type Model, type Attention } from "../src/domain/model.ts"

const positive = z.int().positive()
const ids = z.array(z.int().nonnegative())
const routes = {
  num_experts_per_tok: positive,
  moe_intermediate_size: positive,
}
const ds = {
  ...routes,
  n_routed_experts: positive,
  n_shared_experts: positive,
  index_n_heads: positive,
  index_head_dim: positive,
  index_topk: positive,
  q_lora_rank: positive,
  qk_rope_head_dim: positive,
  routed_scaling_factor: z.number().positive(),
  num_nextn_predict_layers: positive,
  scoring_func: z.string(),
}
const v4 = {
  ...ds,
  hc_mult: z.literal(4),
  hc_sinkhorn_iters: positive,
  sliding_window: positive,
  head_dim: positive,
  o_groups: positive,
  o_lora_rank: positive,
}
const base = z.object({
  num_hidden_layers: positive,
  hidden_size: positive,
  num_attention_heads: positive,
  num_key_value_heads: positive,
  max_position_embeddings: positive,
})
const config = z.discriminatedUnion("model_type", [
  base.extend({
    ...v4,
    model_type: z.literal("deepseek_v41_text"),
    compress_ratios: z.array(z.union([z.literal(0), z.literal(1), z.literal(2)])),
    kv_source_layer_ids: ids,
    index_source_layer_ids: ids,
    candidate_source_layer_id: positive,
    candidate_block_size: positive,
    candidate_topk_blocks: positive,
    engram_layer_ids: ids,
    engram_num_embeddings: z.array(positive),
    engram_n_heads: positive,
    engram_head_dim: positive,
    engram_max_ngram_size: positive,
    dspark_target_layer_ids: ids,
    dspark_block_size: positive,
    dspark_markov_rank: positive,
    dspark_n_routed_experts: positive,
    dspark_num_experts_per_tok: positive,
  }),
  base.extend({
    ...v4,
    model_type: z.literal("deepseek_v4"),
    num_hash_layers: positive,
    compress_ratios: z.array(z.union([z.literal(0), z.literal(4), z.literal(128)])),
  }),
  base.extend({
    ...ds,
    model_type: z.literal("deepseek_v32"),
    qk_nope_head_dim: positive,
    kv_lora_rank: positive,
    v_head_dim: positive,
    n_group: positive,
    topk_group: positive,
    first_k_dense_replace: positive,
    intermediate_size: positive,
    moe_layer_freq: z.literal(1),
  }),
  base.extend({ model_type: z.literal("qwen3"), head_dim: positive, intermediate_size: positive }),
  base.extend({
    ...routes,
    model_type: z.literal("qwen3_moe"),
    head_dim: positive,
    num_experts: positive,
    decoder_sparse_step: z.literal(1),
    mlp_only_layers: ids.length(0),
    intermediate_size: positive,
  }),
  base.extend({
    ...routes,
    model_type: z.literal("qwen3_5_moe_text"),
    head_dim: positive,
    num_experts: positive,
    layer_types: z.array(z.enum(["full_attention", "linear_attention"])),
    attn_output_gate: z.literal(true),
    linear_key_head_dim: positive,
    linear_num_key_heads: positive,
    linear_num_value_heads: positive,
    linear_value_head_dim: positive,
    linear_conv_kernel_dim: positive,
    shared_expert_intermediate_size: positive,
    mlp_only_layers: ids.length(0),
  }),
])
const schema = z.object({
  id: z.string().regex(/^[a-z0-9-]+$/),
  name: z.string().regex(/^[\w.-]+\/[\w.-]+$/),
  rev: z.string().regex(/^[a-f0-9]{40}$/),
  sha256: z.string().regex(/^[a-f0-9]{64}$/),
  config,
})
const profiles: Record<string, string> = {
  dsv41: "deepseek_v41_text",
  dsv4: "deepseek_v4",
  dsv32: "deepseek_v32",
  "qwen3-8b": "qwen3",
  "qwen3-moe": "qwen3_moe",
  "qwen35-moe": "qwen3_5_moe_text",
}

export function compile(raw: unknown): Model {
  const { config: c, ...source } = schema.parse(raw)
  const check = (ok: unknown, message: string) => {
    if (!ok) throw Error(source.id + " · " + message)
  }
  check(profiles[source.id] === c.model_type, "unknown model profile")
  const count = c.num_hidden_layers
  const v = c.model_type === "deepseek_v41_text" ? c : null
  const hybrid = c.model_type === "qwen3_5_moe_text" ? c : null
  const ds = "q_lora_rank" in c ? c : null
  const multi = "hc_mult" in c ? c : null
  const mla = c.model_type === "deepseek_v32" ? c : null
  check(c.num_attention_heads % c.num_key_value_heads === 0, "incompatible attention heads")
  if (multi) check(multi.compress_ratios.length >= count, "missing compression ratios")
  if (hybrid) {
    check(hybrid.layer_types.length === count, "layer types length")
    check(hybrid.shared_expert_intermediate_size === hybrid.moe_intermediate_size, "shared width")
  }
  if (v) {
    for (const list of [
      v.kv_source_layer_ids,
      v.index_source_layer_ids,
      v.engram_layer_ids,
      v.dspark_target_layer_ids,
    ]) {
      check(
        list.length > 0 && list.every((n, i) => n < count && (!i || n > list[i - 1])),
        "invalid or repeated layer id",
      )
    }
    check(v.engram_num_embeddings.length === v.engram_layer_ids.length, "Engram table count")
    check(
      v.index_source_layer_ids.includes(v.candidate_source_layer_id) &&
        v.kv_source_layer_ids.includes(v.candidate_source_layer_id),
      "candidate source",
    )
    check(
      v.kv_source_layer_ids.every((n) => v.index_source_layer_ids.includes(n)) &&
        v.index_source_layer_ids.every((n) => v.compress_ratios[n] > 0),
      "invalid producers",
    )
    check(v.engram_max_ngram_size === 4 && v.engram_n_heads === 8, "unsupported hash geometry")
  }
  if (mla)
    check(mla.first_k_dense_replace < count && mla.topk_group <= mla.n_group, "invalid dense or group count")
  if (v) check(v.dspark_num_experts_per_tok <= v.dspark_n_routed_experts, "draft experts")
  const build = (index: number, draft = false): Layer => {
    const ratio = draft ? 0 : (multi?.compress_ratios[index] ?? 0)
    let attention: Attention = hybrid?.layer_types[index] === "linear_attention" ? "GDN" : mla ? "DSA" : "GQA"
    if (multi) attention = ratio === 0 ? "SWA" : v ? "CSA2" : ratio === 4 ? "CSA" : "HCA"
    const latest = (list: number[]) => list.findLast((n) => n <= index) ?? null
    const kv = ratio ? (v ? latest(v.kv_source_layer_ids) : index) : null
    const selection = ratio ? (v ? latest(v.index_source_layer_ids) : ratio === 4 ? index : null) : null
    if (v && ratio)
      check(
        kv !== null &&
          selection !== null &&
          v.compress_ratios[kv] === ratio &&
          v.compress_ratios[selection] === ratio,
        "KV or index producer mismatch at " + index,
      )
    const dense = (mla && index < mla.first_k_dense_replace) || c.model_type === "qwen3"
    const experts = dense
      ? 0
      : draft
        ? v!.dspark_n_routed_experts
        : (ds?.n_routed_experts ?? ("num_experts" in c ? c.num_experts : 0))
    const top = !experts
      ? 0
      : draft
        ? v!.dspark_num_experts_per_tok
        : "num_experts_per_tok" in c
          ? c.num_experts_per_tok
          : 0
    check(top <= experts && (dense || (experts > 0 && top > 0)), "invalid expert selection")
    const intermediate =
      experts && "moe_intermediate_size" in c
        ? c.moe_intermediate_size
        : "intermediate_size" in c
          ? c.intermediate_size
          : 0
    check(intermediate > 0, "invalid FFN width")
    return {
      index,
      draft,
      attention,
      ratio,
      kv,
      selection,
      intermediate,
      experts,
      top,
      shared: experts ? (ds?.n_shared_experts ?? (hybrid ? 1 : 0)) : 0,
      hash: c.model_type === "deepseek_v4" && index < c.num_hash_layers,
      memory: !draft && v ? (v.engram_num_embeddings[v.engram_layer_ids.indexOf(index)] ?? null) : null,
      candidates:
        v && selection !== null && selection > v.candidate_source_layer_id
          ? v.candidate_source_layer_id
          : null,
    }
  }
  return {
    ...source,
    dim: c.hidden_size,
    context: c.max_position_embeddings,
    heads: c.num_attention_heads,
    kvHeads: c.num_key_value_heads,
    width: "head_dim" in c ? c.head_dim : c.qk_nope_head_dim + c.qk_rope_head_dim,
    qRank: ds?.q_lora_rank ?? 0,
    kvRank: mla?.kv_lora_rank ?? 0,
    rope: ds?.qk_rope_head_dim ?? 0,
    vHead: mla?.v_head_dim ?? 0,
    streams: multi?.hc_mult ?? 1,
    iterations: multi?.hc_sinkhorn_iters ?? 0,
    window: multi?.sliding_window ?? 0,
    budget: ds?.index_topk ?? 0,
    indexWidth: ds?.index_head_dim ?? 0,
    indexHeads: ds?.index_n_heads ?? 0,
    scale: ds?.routed_scaling_factor ?? 1,
    linear: hybrid
      ? {
          keys: hybrid.linear_num_key_heads,
          values: hybrid.linear_num_value_heads,
          kWidth: hybrid.linear_key_head_dim,
          vWidth: hybrid.linear_value_head_dim,
          kernel: hybrid.linear_conv_kernel_dim,
        }
      : undefined,
    memory: v
      ? { heads: v.engram_n_heads, width: v.engram_head_dim, max: v.engram_max_ngram_size }
      : undefined,
    spark: v
      ? { targets: v.dspark_target_layer_ids, block: v.dspark_block_size, rank: v.dspark_markov_rank }
      : undefined,
    candidate: v
      ? { source: v.candidate_source_layer_id, size: v.candidate_block_size, blocks: v.candidate_topk_blocks }
      : undefined,
    layers: range(count).map((i) => build(i)),
    draft: v ? range(v.num_nextn_predict_layers).map((i) => build(i, true)) : [],
  }
}
