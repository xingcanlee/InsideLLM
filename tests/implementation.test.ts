import { describe, expect, it } from "vitest"
import { models } from "../src/domain/catalog"
import { boundaries, defaults } from "../src/domain/fusion"
import { graphFor } from "../src/domain/graph"
import { inputRole } from "../src/domain/mechanisms/operators"
import { implementations } from "../src/domain/mechanisms/sources"
import { attentionSink } from "../src/domain/mechanisms/terms"
import { parseRoute, tabs } from "../src/domain/navigation"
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
    const paths = new Set<string>()
    for (const m of models)
      for (const l of [...m.layers, ...m.draft]) {
        for (const phase of l.draft ? (["prefill", "decode"] as const) : (["decode"] as const)) {
          for (const s of stepsFor(m, l, phase)) {
            const entries = implementations(m, l, s, phase)
            if (!entries.length) throw Error(`${m.id} L${l.index} ${s.name}`)
            for (const entry of entries) {
              if (entry.backend === "SGLang") {
                if (!m.loop || !entry.path.startsWith("https://www.sglang.io/blog/")) throw Error(entry.path)
              } else paths.add(entry.path)
            }
          }
        }
      }
    for (const path of paths)
      expect(path).toMatch(/^(models|patch|model_executor)\/[a-z0-9_/]+\.py#L\d+(-L\d+)?$/)
    expect(sources("glm54", 26, "attn")[0].backend).toBe("SGLang")
  })
  it("distinguishes layer type, sub-path and parallelism conditions", () => {
    expect(sources("qwen35-27b", 0, "attn")[0].title).toBe("QwenGatedDeltaNetAttention")
    expect(sources("qwen35-27b", 3, "attn")[0].title).toBe("Qwen3NextAttention")
    expect(sources("qwen35-27b", 3, "attn")[1].note).toContain("FlashComm1")
    expect(sources("qwen35-moe", 3, "attn")).toHaveLength(1)
    expect(sources("hy41-flash", 1, "attn", 1)[0].title).toBe("FlashCompressedIndexer")
    expect(sources("hy41-flash", 1, "attn", 0)[0].title).toBe("HYV4FlashAttention")
    expect(sources("kimi-k31-pro", 0, "ffn")[0].title).toBe("KimiMLP")
    expect(sources("kimi-k31-pro", 1, "ffn")[0].title).toBe("KimiMoE")
  })
  it("retains fusion links without offering them for drafts", () => {
    expect(tabs[2]).toBe("实现")
    expect(parseRoute(models, "#/dsv41/layer/14/engram?view=fusion").tab).toBe(2)
    const m = get("dsv41")
    expect(boundaries(m, m.draft[0], defaults)).toEqual([])
    expect(boundaries(m, m.layers[14], defaults)).toHaveLength(3)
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
