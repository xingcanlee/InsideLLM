import { describe, expect, it } from "vitest"
import { graphFor } from "../src/domain/graph"
import { implementations } from "../src/domain/mechanisms/sources"
import { models } from "../src/domain/catalog"
import { ascendSparse } from "../src/domain/mechanisms/ascendSparse"
import { stepsFor, type StepId } from "../src/domain/steps"

const model = (id: string) => models.find((m) => m.id === id)!
function references(id: string, step: StepId, index = 0) {
  const m = model(id)
  return ascendSparse(m, m.layers[index], step)
}
describe("Ascend implementation boundaries", () => {
  it("distinguishes a shared Top-K buffer from a layer-local indexer", () => {
    for (const id of ["glm52", "glm53"]) {
      expect(references(id, "attn", 2).map((s) => s.title)).toContain("AscendSFAIndexerBackend.forward")
      const shared = references(id, "attn", 3)
      expect(shared[0].note).toContain("Layer 2")
      expect(shared.map((s) => s.title)).toEqual([
        "AscendSFAImpl._forward_impl",
        "_should_skip_indexer_init",
        "AscendSFAImpl._get_indexcache_topk_indices",
        "AscendSFAImpl._execute_sparse_flash_attention_process",
      ])
    }
    for (const id of ["dsv32", "glm5", "glm51"]) {
      const entries = references(id, "attn", 3)
      expect(entries[0].note).not.toContain("复用")
      expect(entries[1].title).toBe("AscendSFAIndexerBackend.forward")
    }
    expect(references("glm54", "attn")).toEqual([])
    expect(references("glm54", "ffn")).toEqual([])
  })

  it("labels the optional Xlite adapter separately from the common MLA backend", () => {
    const [adapter, mla] = references("glm47-flash", "attn")
    expect(adapter.note).toContain("仅适用于 Xlite")
    expect(adapter.scope).toBeUndefined()
    expect(mla.scope).toBe("common")
  })

  it("matches MiniMax attention and FFN independently", () => {
    expect(references("minimax-m3", "attn")[0].title).toBe("MiniMaxM3Attention.forward")
    expect(references("minimax-m31-flash", "attn")[0].title).toBe("MiniMaxM3SparseAttention.forward")
    expect(references("minimax-m31-flash", "ffn")[0].title).toBe("MiniMaxM3MLP.forward")
    const m = model("minimax-m3")
    expect(
      ascendSparse(
        m,
        m.layers.find((l) => l.experts)!,
        "ffn",
      )[0].title,
    ).toBe("MiniMaxM3MoE.forward")
  })

  it("keeps HY IndexPool, windows, memory and iHC separate", () => {
    const m = model("hy41-flash")
    const sparse = references(m.id, "attn")
    const window = ascendSparse(
      m,
      m.layers.find((l) => l.attention === "SWA")!,
      "attn",
    )
    for (const entries of [sparse, window]) {
      expect(entries[0]).toMatchObject({ title: "AscendHYV4FlashAttention.forward", role: "compute" })
      expect(entries.some((e) => e.title === "_attend_decode_request")).toBe(true)
    }
    expect(sparse.map((e) => e.title)).toContain("sparse_candidates")
    expect(window.map((e) => e.title)).toContain("window_candidates")
    expect(references(m.id, "memory")).toEqual([])
    expect(
      ascendSparse(
        m,
        m.layers.find((l) => l.memory)!,
        "memory",
      )[0].title,
    ).toBe("FlashEngram.forward")
    expect(references(m.id, "mix")[0].title).toBe("FlashHCPreLayer._eager_forward")
    expect(references(m.id, "write")[0].title).toBe("FlashHCLayer.post")
  })

  it("requires a reviewed call path even when shapes and router match", () => {
    for (const id of ["hy4", "hy4-base", "hy4-preview", "glm54"]) {
      const m = model(id)
      for (const l of m.layers) expect(ascendSparse(m, l, "ffn")).toEqual([])
    }
    const m = model("qwen3-8b")
    for (const step of ["attn", "read", "inject", "ffn"] as const)
      expect(ascendSparse({ ...m, modelType: "new_model" }, m.layers[0], step)).toEqual([])
    expect(ascendSparse({ ...m, window: 128 }, m.layers[0], "attn")).toEqual([])
    const moe = model("dsv32")
    const experts = moe.layers.find((l) => l.experts)!
    expect(ascendSparse(moe, experts, "ffn", "top").map((r) => r.title)).toContain(
      "AscendFusedTopKRouter.is_fused_supported",
    )
    expect(ascendSparse({ ...moe, dim: moe.dim + 1 }, experts, "ffn", "top")).toEqual([])
    expect(ascendSparse({ ...moe, dim: 16 }, experts, "ffn", "weights")).toEqual([])
    expect(ascendSparse({ ...moe, routerGroups: { count: 4, keep: 5 } }, experts, "ffn", "weights")).toEqual(
      [],
    )
  })

  it("locates residual sums at their actual call sites", () => {
    expect(references("qwen3-8b", "read")[0].note).toContain("不执行残差加法")
    expect(references("qwen3-8b", "read", 1)[0].note).toContain("上层 FFN")
    expect(references("qwen3-8b", "inject")[0].note).toContain("残差和")
    expect(references("qwen3-8b", "mix")[0].note).toContain("归一化结果")
    expect(references("qwen3-8b", "write")[0].note).toContain("Layer 1 ")
    expect(references("qwen3-8b", "write", 35)[0].note).toContain("模型末尾")
    for (const id of ["hy3", "hy3-preview", "hy3-preview-base"]) {
      const m = model(id),
        l = m.layers.at(-1)!
      expect(references(id, "write", l.index - 1)[0].scope).toBe("common")
      const step = stepsFor(m, l, "decode").find((s) => s.id === "write")!
      const entries = implementations(m, l, step, "decode")
      expect(entries.some((e) => e.backend === "Ascend")).toBe(false)
      expect(entries[0].title).toBe("HYV3Model.forward")
    }
  })

  it("isolates attention, routing, dispatch, activation and sum from their inputs", () => {
    const refs = (id: string, step: StepId, op: string) => {
      const m = model(id),
        l = m.layers[0]
      const s = stepsFor(m, l, "decode").find((s) => s.id === step)!
      return implementations(m, l, s, "decode", 0, op)
        .filter((r) => r.scope === "common")
        .map((r) => r.title)
    }
    expect(refs("qwen3-8b", "attn", "Qnorm")).toEqual([])
    expect(refs("qwen3-8b", "attn", "reduce")[0]).toContain("BackendImpl")
    expect(refs("qwen3-8b", "ffn", "gate")).toEqual([])
    expect(refs("qwen3-8b", "ffn", "mul")[0]).toContain("SiluAndMul")
    expect(refs("qwen3-8b", "write", "block")).toEqual([])
    expect(refs("qwen3-moe", "ffn", "router")).toEqual([])
    expect(refs("qwen3-moe", "ffn", "dispatch")[0]).toContain("RoutedExperts")
    expect(refs("qwen3-moe", "ffn", "top")[0]).toContain("TopKRouter")
    expect(refs("kimi-k26", "attn", "out")).toEqual([])
  })

  it("keeps ordinary Kimi MLA conditional, separate from the GLM Xlite adapter", () => {
    const m = model("kimi-k26")
    for (const l of m.layers) {
      const refs = ascendSparse(m, l, "attn")
      expect(refs.every((s) => s.scope === "common")).toBe(true)
      expect(refs.map((s) => s.title)).toEqual([
        "AscendMLAImpl.forward",
        "AscendMultiHeadLatentAttention.forward",
        "mla_forward",
        "NPUPlatform._select_attn_backend_cls",
        "AscendMLABackend.get_impl_cls",
      ])
    }
  })

  it("keeps the Qwen offset consistent in the formula and operator graph", () => {
    for (const m of models.filter((m) =>
      ["qwen3_next", "qwen3_5_text", "qwen3_5_moe_text", "qwen3"].includes(m.modelType),
    )) {
      const offset = m.modelType !== "qwen3"
      for (const l of m.layers) {
        for (const step of stepsFor(m, l, "decode")) {
          const read = step.id === "read" || step.id === "mix"
          if (!read && !(step.id === "attn" && l.attention === "GQA")) continue
          if (read) expect(step.formula.includes("1+\\gamma")).toBe(offset)
          const nodes = graphFor(m, l, step, "decode")
          for (const id of read ? ["norm"] : ["Qnorm", "Knorm"]) {
            const node = nodes.find((n) => n.id === id)
            expect(node).toBeDefined()
            expect(!!node?.formula?.includes("1+\\gamma")).toBe(offset)
          }
        }
      }
    }
  })

  it("limits generic operators to compatible steps", () => {
    for (const step of ["attn", "read", "ffn", "inject"] as const) {
      expect(references("qwen3-8b", step)[0].scope).toBe("common")
    }
    expect(references("qwen3-moe", "ffn")[0].title).toContain("TopKRouter")
    expect(references("dsv4", "read")).toEqual([])
    expect(references("dsv4", "ffn")).toEqual([])
    expect(references("qwen35-moe", "attn")).toEqual([])
    for (const m of models) {
      for (const l of m.layers) {
        for (const { id } of stepsFor(m, l, "decode")) {
          for (const entry of ascendSparse(m, l, id)) {
            if (entry.kind !== "code" || entry.backend !== "Ascend" || !entry.note)
              throw new Error(`Unqualified source ${m.id} ${l.index} ${id}`)
          }
        }
      }
    }
  })
})
