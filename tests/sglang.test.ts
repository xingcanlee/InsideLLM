import { describe, expect, it } from "vitest"
import { models } from "../src/domain/catalog"
import { sglangSources } from "../src/domain/mechanisms/sglang"
import type { Attention } from "../src/domain/model"
import type { StepId } from "../src/domain/steps"

const get = (id: string) => models.find((m) => m.id === id)!
const entries = (id: string, layer: number | Attention, step: StepId = "attn") => {
  const m = get(id)
  const l = typeof layer === "number" ? m.layers[layer] : m.layers.find((l) => l.attention === layer)!
  return sglangSources(m, l, step)
}
const entry = (...args: Parameters<typeof entries>) => entries(...args)[0]

describe("SGLang model sources", () => {
  it("keeps verified attention and FFN entries on main layers only", () => {
    for (const m of models) {
      if (m.loop) continue
      for (const l of m.layers)
        for (const step of ["attn", "ffn"] as const) {
          const sources = sglangSources(m, l, step)
          const [s] = sources
          if (
            sources.some((e) => !e.role || (e.role !== "compute" && !e.note)) ||
            !sources.some((e) => e.role === "compute" || e.role === "partial" || e.role === "conditional") ||
            s?.role === "setup" ||
            new Set(sources.map((e) => e.path)).size !== sources.length
          )
            throw Error(
              `${m.id} L${l.index} ${step} missing execution evidence or duplicate: ${JSON.stringify(sources)}`,
            )
          if (!s || s.backend !== "SGLang" || s.kind !== "code" || !s.title || !s.path)
            throw Error(`${m.id} L${l.index} ${step}${JSON.stringify(s)}`)
        }
      for (const l of m.draft) expect(sglangSources(m, l, "attn")).toEqual([])
    }
    expect(entry("glm54", 0)).toBeUndefined()
  })
  it("separates DSA index sharing, MLA, and sparse model-specific branches", () => {
    expect(entry("glm52", 3).note).toContain("L2")
    expect(entry("glm53", 2).note).not.toContain("复用")
    expect(entry("glm47-flash", 0).title).toContain("AttentionMLA.forward")
    expect(entry("minimax-m3", "MSA").note).toContain("索引 Q")
    expect(entry("minimax-m3", "GQA").note).toContain("全注意力")
    for (const [type, indexer] of [
      ["SWA", "FlashWindowIndexer.forward"],
      ["DSA", "FlashIndexPool.forward"],
    ] as const) {
      const refs = entries("hy4-flash", type)
      expect(refs[0]).toMatchObject({ title: "HYV4FlashAttention.forward", role: "dispatch" })
      expect(refs.filter((e) => e.role === "partial").map((e) => e.title)).toEqual([indexer])
      expect(refs.find((e) => e.role === "conditional")?.title).toContain("forward_absorb_core")
    }
    expect(entry("kimi-k31-pro", "DSA").note).toContain("DSA")
    expect(entry("kimi-k3", "KDA").title).toContain("DeltaAttention")
  })
  it("separates MQA bindings, local compression and index reuse", () => {
    const m = get("dsv41")
    for (const l of m.layers) {
      const refs = sglangSources(m, l, "attn")
      expect(refs[0]).toMatchObject({ title: "MQALayer.forward", role: "compute" })
      expect(refs.some((e) => e.role === "setup")).toBe(l.attention === "CSA2")
      expect(refs.some((e) => e.title === "MQALayer._forward_prepare")).toBe(
        l.kv === l.index || l.selection === l.index,
      )
    }
    expect(entries("dsv4", "HCA").some((e) => e.title.includes("C4Indexer"))).toBe(false)
    expect(entries("dsv4", "CSA").find((e) => e.title.includes("C4Indexer"))?.role).toBe("partial")
    expect(entries("glm52", 3).find((e) => e.title.includes("__init__"))?.role).toBe("setup")
    expect(entries("kimi-k26", 0).some((e) => e.title.includes("absorb_prepare"))).toBe(false)
  })
  it("distinguishes conditional expert bodies from the dispatch entry", () => {
    for (const id of [
      "glm45",
      "glm47-flash",
      "dsv32",
      "qwen3-moe",
      "minimax-m2",
      "minimax-m3",
      "hy3",
      "kimi-k3",
    ]) {
      const m = get(id)
      const refs = sglangSources(
        m,
        m.layers.find((l) => l.experts)!,
        "ffn",
      )
      expect(refs[0].role).toBe("conditional")
      expect(refs[0].title).toMatch(/forward_normal|_forward_single_stream|_forward_unfused/)
      expect(refs[1].role).toBe("dispatch")
    }
  })
  it("separates local and lagged mHC operations from CUDA layer handoffs", () => {
    expect(entry("dsv41", 0, "read").note).toContain("首层")
    expect(entry("dsv41", 0, "mix").note).not.toContain("首层")
    for (const id of ["read", "mix"] as const) {
      expect(entry("dsv4", 1, id)).toMatchObject({
        title: "DeepseekV4DecoderLayerBase.hc_pre",
        role: "compute",
      })
      expect(entry("dsv41", 1, id)).toMatchObject({ title: "mhc._combine", role: "conditional" })
    }
    for (const id of ["inject", "write"] as const) {
      expect(entry("dsv4", 1, id).title).toBe("mhc.post")
      expect(entry("dsv41", 1, id).title).toBe(id === "inject" ? "mhc.run_attn_post" : "mhc.run_moe_post")
      expect(entries("dsv41", 1, id).map((e) => e.role)).toEqual(["compute", "dispatch", "boundary"])
    }
  })
  it("locates iHC handoffs across HY4, HY4 Flash memory and terminal layers", () => {
    expect(entry("hy4", 0, "read").title).toBe("HYV4HCLayer.pre")
    expect(entry("hy4", 0, "write").title).toBe("HYV4HCLayer.post")
    expect(entries("hy4", 0, "inject")[1]).toMatchObject({ title: "HYV4HCLayer.post", role: "conditional" })
    expect(entries("hy4", 0, "mix")[1]).toMatchObject({ title: "HYV4HCLayer.pre", role: "conditional" })
    for (const id of ["hy4-flash", "hy4-flash-base", "hy41-flash"]) {
      const m = get(id)
      for (const l of m.layers) {
        const next = m.layers[l.index + 1]
        const [op, owner] = sglangSources(m, l, "write")
        expect(op.title).toBe(
          next && next.memory === null
            ? "HYV4FlashDecoderLayer._ihc_pre"
            : "HYV4FlashDecoderLayer._finish_post",
        )
        expect(owner.title).toBe(next ? "HYV4FlashDecoderLayer.forward" : "HYV4FlashModel.forward")
        if (next) expect(op.note).toContain(`L${next.index}`)
        const input = sglangSources(m, l, "read")[0]
        expect(input.title).toBe("HYV4FlashDecoderLayer._ihc_pre")
        expect(input.note?.includes("条件记忆")).toBe(l.memory !== null)
      }
    }
  })
  it("follows config aliases and sublayer-specific paths", () => {
    expect(entry("dsv41", "CSA2").note).toContain("V4.1")
    expect(entry("qwen4-moe", "QSA").title).toContain("Qwen4ExpAttentionDecoderLayer")
    expect(entries("qwen38-next", "GDN")).toMatchObject([
      { title: "Qwen3_5GatedDeltaNet.forward", role: "compute" },
      { title: "Qwen4ExpLinearDecoderLayer.forward", role: "boundary" },
    ])
    expect(entry("glm45", 0, "ffn").title).toContain("MLP")
    expect(entry("glm45", 10, "ffn").title).toContain("SparseMoeBlock")
    expect(entry("hy4-flash", 1, "memory").title).toContain("FlashEngram")
    expect(entry("hy4-flash", 0, "memory")).toBeUndefined()
  })
})
