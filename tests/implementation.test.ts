import { describe, expect, it } from "vitest"
import baseline from "../docs/sources.json"
import catalog from "../src/generated/catalog.json"
import { models } from "../src/domain/catalog"
import { boundaries } from "../src/domain/fusion"
import { graphFor } from "../src/domain/graph"
import { inputRole } from "../src/domain/mechanisms/operators"
import { implementations } from "../src/domain/mechanisms/sources"
import { attentionSink } from "../src/domain/mechanisms/terms"
import { href, parseRoute, tabs } from "../src/domain/navigation"
import { stepsFor, type StepId } from "../src/domain/steps"

const get = (id: string) => models.find((m) => m.id === id)!
function sources(id: string, layer: number, step: StepId, path = 0) {
  const m = get(id),
    l = m.layers[layer]
  return implementations(
    m,
    l,
    stepsFor(m, l, "decode").find((s) => s.id === step)!,
    "decode",
    path,
  )
}

describe("module implementations", () => {
  it("resolves every catalog step and keeps technical descriptions separate", () => {
    for (const m of models)
      for (const l of [...m.layers, ...m.draft]) {
        for (const phase of l.draft ? (["prefill", "decode"] as const) : (["decode"] as const)) {
          for (const s of stepsFor(m, l, phase)) {
            const entries = implementations(m, l, s, phase)
            if (!entries.length) throw Error(`${m.id} L${l.index} ${s.name}`)
            for (const entry of entries) {
              if (entry.kind === "article") {
                if (!m.loop || !entry.path.startsWith("https://www.sglang.io/blog/")) throw Error(entry.path)
              } else {
                const { backend, path } = entry
                if (!entry.role && !entry.scope) throw Error(`Unclassified ${backend} ${path}`)
                if (entry.title.includes("__init__") && entry.role !== "setup") throw Error(path)
                if (backend === "SGLang" && !!entry.pr !== !!m.loop) throw Error(m.id)
                const [file, range] = path.split("#")
                const key = backend === "vLLM" ? "vllm" : backend === "Ascend" ? "ascend" : "sglang"
                const root = { vllm: "vllm/", ascend: "vllm_ascend/", sglang: "python/sglang/srt/" }[key]
                if (
                  !Object.hasOwn(baseline.sources[key].sha256, root + file) ||
                  !/^[a-z0-9_/]+\.py#L\d+(-L\d+)?$/.test(path) ||
                  (backend === "SGLang" && !/^L\d+-L\d+$/.test(range))
                )
                  throw Error(path)
              }
            }
          }
        }
      }
  })
  it("keeps call sites, constructors, and actual forward paths separate", () => {
    const first = (id: string, l: number, step: StepId, backend: string) =>
      sources(id, l, step).find((e) => e.backend === backend)
    for (const [step, title] of [
      ["attn", "MultiHeadLatentAttentionWrapper.forward"],
      ["ffn", "Glm4MoeMLP.forward"],
    ] as const) {
      const refs = sources("glm47-flash", 0, step).filter((e) => e.backend === "vLLM")
      expect(refs[0]).toMatchObject({ role: "compute", title })
      expect(refs.at(-1)?.role).toBe("setup")
    }
    expect(first("glm47-flash", 0, "attn", "Ascend")?.role).toBe("setup")
    expect(first("hy41-flash", 0, "ffn", "Ascend")?.role).toBe("setup")
    expect(first("qwen35-27b", 0, "read", "vLLM")?.title).toBe("Qwen3NextDecoderLayer")
    expect(first("qwen35-27b", 63, "write", "vLLM")?.title).toBe("Qwen3NextModel.forward")
    expect(first("qwen35-27b", 63, "write", "Ascend")?.role).toBe("boundary")
    expect(first("qwen4-moe", 1, "ffn", "vLLM")?.role).toBe("conditional")
    expect(first("dsv41", 14, "memory", "Ascend")?.role).toBe("partial")
    expect(first("dsv41", 14, "ffn", "vLLM")?.title).toBe("DeepseekV4MoE.forward")
    expect(first("kimi-k3", 1, "ffn", "Ascend")?.title).toBe("AscendKimiMoE.forward")
    expect(first("kimi-k3", 0, "inject", "Ascend")?.role).toBe("boundary")
    expect(first("kimi-k3", 1, "inject", "Ascend")?.role).toBe("compute")
    expect(first("glm52", 3, "attn", "SGLang")?.role).toBe("conditional")
  })

  it("never upgrades a shared expert output gate to a model-level MoE path", () => {
    const audited = models.filter((m) => m.ffn?.gatedShared)
    expect(audited.length).toBeGreaterThan(0)
    for (const m of audited)
      for (const l of m.layers) {
        if (!l.shared) continue
        const step = stepsFor(m, l, "decode").find((s) => s.id === "ffn")!
        const refs = (op?: string) =>
          implementations(m, l, step, "decode", 0, op).filter((e) => e.backend === "Ascend")
        expect(refs()[0]).toMatchObject({ role: "partial", scope: "common" })
        for (const op of graphFor(m, l, step, "decode"))
          if (refs(op.id).length !== (op.id === "shared" || op.id === "sum" ? 2 : 0))
            throw Error(`Unexpected shared gate ${m.id} ${op.id}`)
      }
  })

  it("follows the GLM loop transition, ordinary write, and final norm separately", () => {
    const getFirst = (i: number) => sources("glm54", i, "write")[0]
    expect(getFirst(24).title).toBe("NormQuantReadout.update_and_read")
    expect(getFirst(25).title).toBe("GlmLoopDecoderLayer._enter_region")
    expect(getFirst(53).title).toBe("GlmLoopDecoderLayer._enter_region")
    expect(getFirst(54).title).toBe("NormQuantReadout.update_and_read")
    expect(getFirst(77).title).toBe("final_norm_pair")
    expect(sources("glm54", 53, "write").some((s) => s.title === "GlmLoopModel.forward")).toBe(true)
  })

  it("maps every GLM loop layer to pinned code and labels the article separately", () => {
    expect(baseline.sources.sglang).toMatchObject(catalog.sglang)
    const m = get("glm54")
    const missing: string[] = []
    for (const l of m.layers)
      for (const s of stepsFor(m, l, "decode")) {
        const entries = implementations(m, l, s, "decode")
        if (
          entries[0].kind !== "code" ||
          entries[0].backend !== "SGLang" ||
          entries.at(-1)?.kind !== "article"
        )
          missing.push(`L${l.index} ${s.id}`)
      }
    expect(missing).toEqual([])
    const loop = (i: number, path = 0) => sources("glm54", i, "attn", path)
    expect(loop(26)[0].title).toBe("DeepseekMLAForwardMixin.forward_absorb_core")
    expect(loop(26).find((s) => s.title === "DeepseekV2AttentionMLA.forward")?.role).toBe("dispatch")
    expect(loop(26, 1)[0].title).toBe("forward_dual_bank")
    expect(loop(27).find((e) => e.title.includes("skip_topk"))?.note).toContain("L26")
    for (const layer of [25, 26, 53, 54]) {
      const entries = loop(layer, 1)
      expect(entries.some((e) => e.title === "_merge_banks")).toBe(layer === 26 || layer === 53)
    }
    expect(loop(54).find((e) => e.title === "GlmLoopDecoderLayer.forward")?.note).toContain("执行步 82")
    expect(sources("glm54", 2, "ffn")[0].title).toBe("DeepseekV2MLP.forward")
    expect(sources("glm54", 3, "ffn")[0].title).toBe("DeepseekV2MoE.forward_normal")
    expect(sources("glm54", 26, "read").some((e) => e.title.includes("damp_beta"))).toBe(true)
    expect(sources("glm54", 53, "write").some((e) => e.title.includes("blend_cycle_output"))).toBe(true)
    expect(sources("glm54", 27, "read").some((e) => e.title.includes("damp_beta"))).toBe(false)
  })
  it("distinguishes layer type, sub-path and parallelism conditions", () => {
    expect(sources("qwen35-27b", 0, "attn")[0]).toMatchObject({
      title: "QwenGatedDeltaNetAttention.forward_cuda",
      role: "conditional",
    })
    expect(
      sources("qwen35-27b", 0, "attn").find((s) => s.title === "QwenGatedDeltaNetAttention.forward")?.role,
    ).toBe("dispatch")
    expect(sources("qwen35-27b", 3, "attn")[0].title).toBe("Qwen3NextAttention")
    expect(sources("qwen35-27b", 3, "attn").some((s) => s.note?.includes("FlashComm1"))).toBe(true)
    expect(sources("qwen35-moe", 3, "attn").map((s) => s.backend)).toEqual(["vLLM", "Ascend", "SGLang"])
    expect(sources("hy41-flash", 1, "attn", 1)[0].title).toBe("FlashCompressedIndexer")
    expect(sources("hy41-flash", 1, "attn", 0)[0].title).toBe("HYV4FlashAttention")
    expect(sources("hy41-flash", 1, "attn", 1)[1].title).toBe("HYV4FlashAttention")
    expect(sources("hy41-flash", 2, "attn", 1).filter((s) => s.backend === "vLLM")).toHaveLength(1)
    expect(sources("kimi-k31-pro", 0, "ffn")[0].title).toBe("KimiMLP")
    expect(sources("kimi-k31-pro", 1, "ffn")[0].title).toBe("KimiMoE")
  })
  it("retains a selected operator only in a module implementation link", () => {
    const link = "#/dsv4/layer/6/attn?tab=2&sourceOp=topk"
    const route = parseRoute(models, link)
    expect(href(route)).toBe(link)
    expect(href({ ...route, tab: 1 })).not.toContain("sourceOp")
    expect(parseRoute(models, link.replace("tab=2", "tab=0")).sourceOp).toBe("")
    expect(parseRoute(models, link + "%2Fbad").sourceOp).toBe("")
    expect(route.op).toBe("")
  })
  it("keeps HCA, SWA and CSA sources distinct, including operator deep links", () => {
    const m = get("dsv4")
    const resolve = (i: number, op?: string) => {
      const l = m.layers[i]
      return implementations(
        m,
        l,
        stepsFor(m, l, "decode").find((s) => s.id === "attn")!,
        "decode",
        0,
        op,
      )
    }
    expect(
      resolve(6, "topk").filter((e) => e.backend !== "SGLang" && e.title === "DeepseekV4Indexer.forward"),
    ).toHaveLength(2)
    expect(resolve(6, "compress").find((e) => e.backend === "Ascend")?.title).toBe("Compressor.forward")
    expect(resolve(3).some((e) => e.title.includes("Indexer"))).toBe(false)
    expect(resolve(3).some((e) => e.title === "Compressor.forward")).toBe(true)
    expect(resolve(0).some((e) => /Compressor|Indexer/.test(e.title))).toBe(false)
    expect(sources("dsv41", 14, "attn").some((e) => e.title.includes("compress_and_write"))).toBe(true)
    expect(sources("dsv41", 21, "attn").some((e) => e.title.includes("compress_and_write"))).toBe(false)
    expect(sources("glm54", 26, "attn").every((e) => e.backend === "SGLang")).toBe(true)
  })
  it("limits Engram deep links to the hash orders configured for each model", () => {
    const order = (model: string, gram: number) =>
      parseRoute(models, `#/${model}/layer/1/memory?gram=${gram}`).gram + 2
    expect(order("dsv41", 2)).toBe(4)
    expect(order("hy41-flash", 2)).toBe(3)
    expect(order("hy41-flash", 0)).toBe(2)
  })
  it("retains fusion links without offering them for drafts", () => {
    expect(tabs[2]).toBe("实现")
    expect(parseRoute(models, "#/dsv41/layer/14/engram?view=fusion").tab).toBe(2)
    const m = get("dsv41")
    expect(boundaries(m, m.draft[0], "attn")).toEqual([])
    expect(boundaries(m, m.layers[14], "memory")).toMatchObject([
      { from: 13, to: 14, blocker: expect.stringContaining("Engram") },
    ])
  })
  it.each(["hy4", "hy41-flash", "dsv41"])(
    "uses the same sink name for %s in the table, node and port",
    (id) => {
      const m = get(id),
        l = m.layers[1],
        s = stepsFor(m, l, "decode").find((step) => step.id === "attn")!
      const ops = graphFor(m, l, s, "decode")
      expect(s.rows.map(([name]) => name)).toContain(attentionSink)
      expect(ops.find((op) => op.id === "sink")?.name).toBe(attentionSink)
      const softmax = ops.find((op) => op.id === "softmax")!
      expect(inputRole(softmax, "sink", softmax.inputs.sink)).toBe(attentionSink)
    },
  )
})
