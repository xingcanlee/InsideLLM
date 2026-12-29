import { describe, it, expect } from "vitest"
import temml from "temml"
import { graphFor, layoutKey, type Layout } from "../src/domain/graph"
import { stepsFor, type StepId } from "../src/domain/steps"
import type { Layer, Phase } from "../src/domain/model"
import { metrics } from "../src/domain/metrics"
import { describeLayer, overviewBands } from "../src/domain/overview"
import { href, parseRoute } from "../src/domain/navigation"
import anchors from "../src/generated/anchors.json"
import { sourcePath } from "../src/domain/mechanisms/sources"
import { nodeFormula } from "../src/domain/mechanisms/formulas"
import layoutData from "../src/generated/layouts.json"

import { models, filterModels } from "../src/domain/catalog"
import { overviewLayout } from "../src/domain/panorama"
import { cedSection } from "../src/domain/mechanisms/flash"
const m = models.find((m) => m.id === "dsv41")!
function graph(l: Layer, id: StepId = "attn", phase: Phase = "decode") {
  const step = stepsFor(m, l, phase).find((s) => s.id === id)!
  return graphFor(m, l, step, phase)
}
function ports(l: Layer, id: StepId = "attn", phase: Phase = "decode") {
  const ops = graph(l, id, phase)
  return Object.fromEntries(ops.map((n) => [n.id, Object.values(n.inputs).map((p) => p.node)]))
}
describe("V4.1 semantic contract", () => {
  it("bounds CED by the text backbone and verifies the same split on each release", () => {
    const versions = filterModels("CED", "")
    expect(versions.map((e) => e.m.id).sort()).toEqual(["dsv41", "dsv41-1017", "dsv41-base"])
    for (const { m } of versions) {
      expect(m.flash?.decoderStart).toBe(20)
      expect(cedSection(m, m.layers[19])?.span).toBe("L0–L19")
      expect(cedSection(m, m.layers[20])?.span).toBe("L20–L39")
      expect(m.layers.slice(20).every((l) => l.kv === 20)).toBe(true)
      const searchable = [...m.layers, ...m.draft].map((l) => describeLayer(m, l))
      expect(searchable.filter((t) => t.text.includes("ced")).map((t) => t.layer)).toEqual(m.layers)
      expect(searchable.filter((t) => t.tags.includes("因果编码器")).map((t) => t.layer)).toEqual(
        m.layers.slice(0, 20),
      )
      expect(searchable.filter((t) => t.tags.includes("解码器")).map((t) => t.layer)).toEqual(
        m.layers.slice(20),
      )
    }
  })
  it("preserves the CED boundary and KV sources across row wraps", () => {
    for (const width of [310, 390, 768, 840, 1280, 1600]) {
      const { bands, dependencies, paths } = overviewLayout(m, width)
      expect(bands.filter((b) => b.heading).map((b) => [b.first.index, b.heading?.span])).toEqual([
        [0, "L0–L19"],
        [20, "L20–L39"],
      ])
      expect(paths).toContainEqual(expect.objectContaining({ from: "L19", to: "L20" }))
      expect(dependencies.filter((d) => d.kind === "kv" && d.from === 20).map((d) => d.to)).toEqual(
        m.layers.slice(21).map((l) => l.index),
      )
    }
  })
  it("normalizes legacy CED links to the shared overview", () => {
    expect(href(parseRoute(models, "#/dsv41?phase=prefill&prompt=513&prefix=1"))).toBe("#/dsv41")
  })
  it("distinguishes concatenation, dot products, gated injection and cross-layer inputs", () => {
    const kind = (l: Layer, id: StepId, node: string) => graph(l, id).find((op) => op.id === node)?.kind
    expect(kind(m.layers[14], "memory", "dot")).toBe("dot")
    expect(kind(m.layers[14], "memory", "gate")).toBe("gating")
    expect(kind(m.layers[14], "memory", "update")).toBe("elementwise")
    expect(kind(m.layers[26], "attn", "topk")).toBe("reference")
    expect(kind(m.draft[0], "taps", "cat")).toBe("concat")
    expect(kind(m.draft[2], "head", "concat")).toBe("concat")
    expect(kind(m.draft[2], "attn", "visible")).toBe("concat")
  })
  it("groups each attention run by shared KV and index without skipping or reordering layers", () => {
    const bands = overviewBands(m)
    const rows = bands.flatMap((b) => b.rows)
    expect(rows.map((row) => row[0].index)).toEqual([0, 2, 8, 14, 20, 24, 28, 32, 36])
    expect(rows.flat()).toEqual(m.layers)
    for (const row of rows)
      expect(row.every((l) => l.kv === row[0].kv && l.selection === row[0].selection)).toBe(true)
  })
  it.each(["glm52", "glm53"])("%s shares only Top-K positions", (id) => {
    const glm = models.find((model) => model.id === id)!
    for (const l of glm.layers) {
      const item = describeLayer(glm, l)
      expect(item.action).toBe(l.selection === l.index ? "计算 Top-K" : "复用 Top-K")
      expect(item.tags).toContain(item.action)
      expect(item.tags).not.toContain("复用 KV")
      expect(item.tags).not.toContain("复用 KV+Top-K")
    }
  })
  it("derives the panorama, search and attention plan from the same producers", () => {
    const entries = m.layers.map((l) => describeLayer(m, l))
    const byTag = (tag: string) => entries.filter((x) => x.tags.includes(tag)).map((x) => x.layer.index)
    expect(byTag("计算 KV")).toEqual([2, 8, 14, 20])
    expect(byTag("生成候选池")).toEqual([20])
    expect(byTag("重算 Top-K")).toEqual([24, 28, 32, 36])
    expect(byTag("计算 Top-K")).toEqual([2, 8, 14, 20, 24, 28, 32, 36])
    expect(byTag("复用 KV+Top-K")).toHaveLength(30)
    expect(byTag("复用 KV")).toHaveLength(34)
    expect(entries[24].tags).toEqual(expect.arrayContaining(["复用 KV", "重算 Top-K"]))
    expect(entries[24].tags).not.toContain("复用 KV+Top-K")
    expect(entries[25].details).toEqual(expect.arrayContaining(["复用 L20 的全局 KV", "复用 L24 的 Top-K"]))
    expect(byTag("DSpark 输入")).toEqual([37, 38, 39])
    for (const { layer, sharing: s } of entries) {
      const g = ports(layer)
      expect(!!g.compress).toBe(s.producer)
      expect(!!g["index-score"]).toBe(s.localIndex)
      expect(!!g.blocks).toBe(s.publishes)
      expect(!!g.candidates).toBe(s.reselect)
      if (s.producer)
        expect(g).toMatchObject({
          compress: ["norm"],
          wk: ["compress"],
          cache: ["compress"],
          "index-key": ["wk"],
        })
      if (s.localIndex) expect(g).toMatchObject({ "index-weights": ["norm"], "index-q": ["qnorm"] })
    }
  })
  it("includes grouped projections, normalization, sink, and inverse rotation at every decode layer", () => {
    for (const layer of [...m.layers, ...m.draft]) {
      expect(ports(layer)).toMatchObject({
        qnorm: ["latent"],
        qproj: ["qnorm"],
        kvnorm: ["kvproj"],
        "kv-rope": ["kvnorm"],
        kv: ["kv-rope"],
        softmax: ["attn-score", "sink"],
        inverse: ["reduce"],
        "wo-a": ["inverse"],
        out: ["wo-a"],
      })
      const step = stepsFor(m, layer, "decode").find((s) => s.id === "attn")!
      expect(metrics(m, layer, step)).toMatchObject({
        total: 75497472,
        formula: String.raw`8\times 4096\times 1024+8192\times 5120`,
      })
    }
  })
  it("separates per-stage cache writes from draft attention and confidence logits from probabilities", () => {
    for (const l of m.draft) {
      const pre = ports(l, "attn", "prefill"),
        decode = ports(l)
      expect(pre).toEqual({
        main: [],
        kvproj: ["main"],
        kvnorm: ["kvproj"],
        "kv-rope": ["kvnorm"],
        cache: ["kv-rope"],
      })
      expect(decode.main).toBeUndefined()
      expect(decode.visible).toEqual(["kv", "context"])
      expect(decode.kvproj).toEqual(["norm"])
    }
    expect(ports(m.draft[2], "head")).toMatchObject({ accept: ["confidence"], confidence: ["concat"] })
    expect(
      new Set(["attn", "ffn", "head", "taps"].map((id) => sourcePath(id as StepId, true, "decode", "vllm")))
        .size,
    ).toBe(4)
    expect(sourcePath("attn", true, "prefill", "ascend")).toBe(
      anchors.ascend["DeepseekV41DSparkModel.precompute_and_store_context_kv"].split("/").at(-1),
    )
  })
  it("keeps channel weights, router clamp and delayed mHC boundary explicit", () => {
    const l = m.layers[14]
    expect(ports(l, "memory").dot).toContain("channel")
    const ffn = graph(l, "ffn")
    expect(ffn.find((n) => n.id === "activation")?.formula).toContain("min(g,10)")
    expect(ffn.find((n) => n.id === "router")?.formula).toContain(String.raw`\sqrt{\operatorname{softplus}`)
    expect(graph(l, "mix").find((n) => n.id === "pre")?.name).toBe("Attention pre-mix")
    expect(graph(l, "write").find((n) => n.id === "weight")?.formula).toContain("2\\sigma")
    expect(m.checkpoint).toMatchObject({ format: "FP8", expert: "FP4", visionLayers: 32 })
  })
  it("renders distinct operator formulas", () => {
    const tex = new Set<string>()
    for (const l of [...m.layers, ...m.draft])
      for (const phase of ["decode", "prefill"] as const)
        for (const s of stepsFor(m, l, phase))
          for (const n of graph(l, s.id, phase)) {
            const f = nodeFormula(n, true)
            if (f) tex.add(f)
          }
    for (const t of tex) expect(temml.renderToString(t, { throwOnError: true })).toContain("<math")
  })
  it("does not share a wire between independent operator outputs", () => {
    const seen = new Set<string>()
    for (const layer of [...m.layers, ...m.draft])
      for (const step of stepsFor(m, layer, "decode")) {
        const ops = graph(layer, step.id),
          key = layoutKey(ops)
        if (seen.has(key)) continue
        seen.add(key)
        const layout = (layoutData as unknown as Record<string, Layout>)[key]
        const edges = ops.flatMap((n) => Object.values(n.inputs))
        const lines = layout.lines.flatMap((d, i) => {
          const pts = d
            .slice(1)
            .split("L")
            .map((x) => x.split(" ").map(Number))
          return pts.slice(1).map((p, j) => ({ a: p, b: pts[j], from: edges[i].node }))
        })
        for (const [i, u] of lines.entries())
          for (const v of lines.slice(i + 1))
            for (const k of [0, 1]) {
              if (u.from === v.from || u.a[k] !== u.b[k] || v.a[k] !== v.b[k] || u.a[k] !== v.a[k]) continue
              const t = 1 - k,
                lo = Math.max(Math.min(u.a[t], u.b[t]), Math.min(v.a[t], v.b[t]))
              const hi = Math.min(Math.max(u.a[t], u.b[t]), Math.max(v.a[t], v.b[t]))
              expect(hi - lo, `${u.from} overlaps ${v.from}`).toBeLessThanOrEqual(0)
            }
      }
  })
  it("discards unrelated parameters from deep links", () => {
    const canonical = (suffix: string) => href(parseRoute(models, "#/dsv41/" + suffix))
    expect(canonical("layer/14?tab=2&phase=prefill&token=10&stream=1&gram=0&mask=0")).toBe("#/dsv41/layer/14")
    expect(canonical("layer/24/attn?path=1&expert=8&slot=2")).toBe("#/dsv41/layer/24/attn?path=1")
    expect(canonical("dspark/2/head?phase=prefill&expert=3")).toBe("#/dsv41/dspark/2/attn?phase=prefill")
    expect(canonical("layer/14/memory?gram=0&mask=0")).toBe("#/dsv41/layer/14/memory?gram=0&mask=0")
  })
})
