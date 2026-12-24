import { range, type Layer } from "../../src/domain/model.ts"
import type { Config, Check } from "../schema.ts"

type HY = Extract<Config, { model_type: "hy_v3" } | { enable_ihc: true }>
export function hunyuan(c: HY, check: Check) {
  const count = c.num_hidden_layers
  const v = c.model_type === "hy_v3" ? null : c
  const f = c.model_type === "hy_v4_flash" ? c : null
  const experts = c.model_type === "hy_v3" ? c.num_experts : c.n_routed_experts
  const shared = c.model_type === "hy_v3" ? c.num_shared_experts : c.n_shared_experts
  check(c.num_experts_per_tok <= experts, "invalid routing budget")
  if (v) {
    check(
      [v.layer_types, v.mlp_layer_types, v.indexer_types].every((a) => a.length === count),
      "invalid HY schedule",
    )
    check(v.qk_nope_head_dim + v.qk_rope_head_dim === v.qk_head_dim, "inconsistent MLA head")
  }
  const memory = new Map<number, number>()
  if (f) {
    check(
      f.swa_qk_nope_head_dim === f.qk_nope_head_dim &&
        f.swa_qk_rope_head_dim === f.qk_rope_head_dim &&
        f.swa_v_head_dim === f.v_head_dim,
      "unsupported window head shape",
    )
    check(
      f.compressed_indexer_group_topk * f.compressed_indexer_compress_ratio === f.index_topk &&
        f.indexer_types.every((x) => x === "full"),
      "invalid IndexPool schedule",
    )
    check(f.engram_n_embed_per_ngram % f.engram_n_head_per_ngram === 0, "uneven Engram heads")
    for (const id of f.engram_layer_ids) {
      const sizes = f.engram_layer_head_vocab_sizes[id]
      check(
        id <= count &&
          !memory.has(id - 1) &&
          sizes?.length === f.engram_max_ngram_size - 1 &&
          sizes.every((row) => row.length === f.engram_n_head_per_ngram),
        "invalid Engram tables",
      )
      // Tencent numbers Engram tables from one, unlike the attention schedule.
      memory.set(
        id - 1,
        sizes.flat().reduce((a, b) => a + b, 0),
      )
    }
  }
  let selection: number | null = null
  return {
    implementation: v
      ? "models/" + (f ? "hy_v4_flash" : "hy_v4") + "/nvidia/model.py"
      : "model_executor/models/hy_v3.py",
    width: c.model_type === "hy_v3" ? c.head_dim : c.qk_head_dim,
    rope: c.model_type === "hy_v3" ? c.head_dim : c.qk_rope_head_dim,
    qRank: v?.q_lora_rank ?? 0,
    kvRank: v?.kv_lora_rank ?? 0,
    vHead: v?.v_head_dim ?? 0,
    qkNorm: v ? undefined : ("head" as const),
    indexHeads: f?.compressed_indexer_num_attention_heads ?? v?.index_n_heads ?? 0,
    indexWidth: f?.compressed_indexer_head_dim ?? v?.index_head_dim ?? 0,
    budget: v?.index_topk ?? 0,
    window: f?.sliding_window ?? 0,
    streams: v?.hc_mult ?? 1,
    iterations: 0,
    router: "sigmoid" as const,
    scale: c.model_type === "hy_v3" ? c.router_scaling_factor : c.routed_scaling_factor,
    ffn: v
      ? {
          routedLimit: v.swiglu_limit,
          latent: f ? { width: f.routed_expert_hidden_size, preUpNorm: false } : undefined,
          postNorm: !!f,
        }
      : undefined,
    hy4: v
      ? {
          eps: v.hc_eps,
          flash: f
            ? {
                pool: { size: f.compressed_indexer_compress_ratio, groups: f.compressed_indexer_group_topk },
                swaHeads: f.swa_num_attention_heads,
              }
            : undefined,
        }
      : undefined,
    memory: f
      ? {
          heads: f.engram_n_head_per_ngram,
          width: f.engram_n_embed_per_ngram / f.engram_n_head_per_ngram,
          max: f.engram_max_ngram_size,
        }
      : undefined,
    layers: range(count).map((index): Layer => {
      const dense =
        c.model_type === "hy_v3" ? index < c.first_k_dense_replace : c.mlp_layer_types[index] === "dense"
      if (v && !f) {
        if (v.indexer_types[index] === "full") selection = index
        check(selection !== null, "missing HY index source")
      }
      return {
        index,
        draft: false,
        attention: !v ? "GQA" : v.layer_types[index] === "sliding_attention" ? "SWA" : "DSA",
        selection,
        ratio: 0,
        kv: null,
        candidates: null,
        experts: dense ? 0 : experts,
        shared: dense ? 0 : shared,
        top: dense ? 0 : c.num_experts_per_tok,
        hash: false,
        intermediate: dense ? c.intermediate_size : c.moe_intermediate_size,
        memory: memory.get(index) ?? null,
      }
    }),
    draft: [],
  }
}
