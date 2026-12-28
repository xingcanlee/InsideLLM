import { range, type Layer, type Attention } from "../../src/domain/model.ts"
import type { Config, Check } from "../schema.ts"

type DeepSeekConfig = Exclude<
  Extract<Config, { q_lora_rank: number }>,
  { model_type: "kimi_linear" } | { enable_ihc: true }
>
export function deepseek(c: DeepSeekConfig, check: Check) {
  const count = c.num_hidden_layers
  const v = c.model_type === "deepseek_v41_text" ? c : null
  const multi = "hc_mult" in c ? c : null
  const gl = c.model_type === "glm_loop_text" ? c : null
  const glm = c.model_type === "glm_moe_dsa" ? c : gl
  if (gl) {
    check(
      gl.loop_prelude_layers + gl.loop_layers + gl.loop_coda_layers === count &&
        gl.layer_types.length === count,
      "invalid loop partition",
    )
    check(gl.indexer_types[gl.loop_prelude_layers] === "full", "loop must start with a fresh index")
  }
  const mla = "kv_lora_rank" in c ? c : null
  const lite = c.model_type === "glm4_moe_lite" || c.model_type === "kimi_k2"
  const sources: number[] = []
  if (glm) {
    check(glm.qk_head_dim === glm.qk_nope_head_dim + glm.qk_rope_head_dim, "inconsistent QK dimensions")
    check(
      glm.indexer_types !== undefined || !glm.index_topk_freq || glm.index_topk_freq === 1,
      "missing index sharing schedule",
    )
    if (glm.indexer_types)
      check(
        glm.indexer_types.length === count && glm.indexer_types[0] === "full",
        "invalid index sharing schedule",
      )
    if (glm.mlp_layer_types)
      check(
        glm.mlp_layer_types.length === count &&
          glm.mlp_layer_types.every((t, i) => (t === "dense") === i < glm.first_k_dense_replace),
        "invalid dense prefix",
      )
    glm.indexer_types?.forEach((t, i) => sources.push(t === "full" ? i : sources[i - 1]))
  }
  if (multi) check(multi.compress_ratios.length >= count, "missing compression ratios")
  if (v) {
    check(v.num_attention_heads % v.o_groups === 0, "incompatible output groups")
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
    // CED splits the text backbone in half (report §2.2). Verify the
    // decoder's single global KV owner independently of the candidate pool.
    const split = count / 2
    check(
      Number.isInteger(split) &&
        v.kv_source_layer_ids.at(-1) === split &&
        v.candidate_source_layer_id === split &&
        v.compress_ratios.slice(split, count).every((ratio) => ratio === 1),
      "unsupported V4.1 CED decoder layout",
    )
    check(v.engram_max_ngram_size === 4 && v.engram_n_heads === 8, "unsupported hash geometry")
  }
  if (mla)
    check(mla.first_k_dense_replace < count && mla.topk_group <= mla.n_group, "invalid dense or group count")
  if (v) check(v.dspark_num_experts_per_tok <= v.dspark_n_routed_experts, "draft experts")
  const build = (index: number, draft = false): Layer => {
    const ratio = draft ? 0 : (multi?.compress_ratios[index] ?? 0)
    const attention: Attention = lite
      ? "MLA"
      : mla
        ? "DSA"
        : ratio === 0
          ? "SWA"
          : v
            ? "CSA2"
            : ratio === 4
              ? "CSA"
              : "HCA"
    const latest = (list: number[]) => list.findLast((n) => n <= index) ?? null
    const kv = ratio ? (v ? latest(v.kv_source_layer_ids) : index) : null
    const selection = glm?.indexer_types
      ? sources[index]
      : ratio
        ? v
          ? latest(v.index_source_layer_ids)
          : ratio === 4
            ? index
            : null
        : null
    if (v && ratio)
      check(
        kv !== null &&
          selection !== null &&
          v.compress_ratios[kv] === ratio &&
          v.compress_ratios[selection] === ratio,
        "KV or index producer mismatch at " + index,
      )
    const dense = mla && index < mla.first_k_dense_replace
    const experts = dense ? 0 : draft && v ? v.dspark_n_routed_experts : c.n_routed_experts
    const top = dense ? 0 : draft && v ? v.dspark_num_experts_per_tok : c.num_experts_per_tok
    check(top <= experts, "invalid expert selection")
    const intermediate = dense ? mla.intermediate_size : c.moe_intermediate_size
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
      shared: experts ? c.n_shared_experts : 0,
      hash: c.model_type === "deepseek_v4" && index < c.num_hash_layers,
      memory: !draft && v ? (v.engram_num_embeddings[v.engram_layer_ids.indexOf(index)] ?? null) : null,
      candidates:
        v && selection !== null && selection > v.candidate_source_layer_id
          ? v.candidate_source_layer_id
          : null,
    }
  }
  return {
    flash: v
      ? {
          decoderStart: count / 2,
          groups: v.o_groups,
          rank: v.o_lora_rank,
          limit: v.swiglu_limit,
          score: v.scoring_func,
        }
      : undefined,
    router: multi ? multi.scoring_func : ("sigmoid" as const),
    routerGroups: c.model_type === "deepseek_v32" ? { count: c.n_group, keep: c.topk_group } : undefined,
    ffn: multi ? { expertLimit: multi.swiglu_limit } : undefined,
    loop: gl
      ? {
          start: gl.loop_prelude_layers,
          length: gl.loop_layers,
          cycles: gl.loop_cycles,
          window: gl.loop_swa_window,
        }
      : undefined,
    width: "head_dim" in c ? c.head_dim : c.qk_nope_head_dim + c.qk_rope_head_dim,
    qRank: c.q_lora_rank,
    kvRank: mla?.kv_lora_rank ?? 0,
    rope: c.qk_rope_head_dim,
    vHead: mla?.v_head_dim ?? 0,
    streams: multi?.hc_mult ?? 1,
    iterations: multi?.hc_sinkhorn_iters ?? 0,
    window: multi?.sliding_window ?? 0,
    budget: "index_topk" in c ? c.index_topk : 0,
    indexWidth: "index_head_dim" in c ? c.index_head_dim : 0,
    indexHeads: "index_n_heads" in c ? c.index_n_heads : 0,
    scale: c.routed_scaling_factor,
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
