import { describe, it, expect } from "vitest"
import facts from "../models/facts.json"
import sources from "../docs/sources.json"
import { compile } from "../scripts/models"
import { stepsFor } from "../src/domain/steps"
import { exampleExperts, slots, windowStart } from "../src/domain/model"
import { graphFor, layoutKey, validateGraph } from "../src/domain/graph"
import { initial, parseRoute, href } from "../src/domain/navigation"
import { defaults, gate, mega, type Scenario } from "../src/domain/fusion"
import catalog from "../src/generated/catalog.json"

const models = facts.map(compile)
const [v41, v4, v32, dense, moe, hybrid] = models
describe("model plans", () => {
  it("compiles the reviewed snapshots without speculative layers leaking into the backbone", () => {
    expect(models.map((m) => m.layers.length)).toEqual([40, 43, 61, 36, 48, 40])
    expect(models.map((m) => m.draft.length)).toEqual([3, 0, 0, 0, 0, 0])
    expect(models.map((m) => m.id)).toEqual(catalog.models.map((m) => m.id))
    expect(v41.rev).toBe(sources.sources.model.revision)
    expect(v41.layers.filter((l) => l.memory).map((l) => l.index)).toEqual([1, 14])
    expect(v41.layers.filter((l) => l.kv === l.index).map((l) => l.index)).toEqual([2, 8, 14, 20])
    expect(v41.layers.filter((l) => l.selection === l.index).map((l) => l.index)).toEqual([
      2, 8, 14, 20, 24, 28, 32, 36,
    ])
  })
  it.each(sources.examples.layers)("L$layer references", (e) => {
    const l = v41.layers[e.layer]
    expect([!!l.memory, l.kv, l.selection, l.candidates !== null]).toEqual([
      e.engram,
      e.kv,
      e.index,
      e.filtered,
    ])
  })
  it("branches by attention, hash routing, shared experts and dense prefix", () => {
    expect(v4.layers.slice(0, 5).map((l) => l.attention)).toEqual(["SWA", "SWA", "CSA", "HCA", "CSA"])
    expect(v4.layers.filter((l) => l.hash).length).toBe(3)
    expect(v32.layers.slice(0, 4).map((l) => l.experts)).toEqual([0, 0, 0, 256])
    expect(dense.layers.every((l) => !l.experts && l.attention === "GQA")).toBe(true)
    expect(moe.layers.every((l) => l.experts === 128 && !l.shared && l.top === 8)).toBe(true)
    expect(hybrid.layers.filter((l) => l.attention === "GDN")).toHaveLength(30)
    expect(hybrid.layers[3]).toMatchObject({ attention: "GQA", shared: 1 })
    expect(v41.draft.every((l) => l.top === 3 && l.experts === 128 && l.attention === "SWA")).toBe(true)
  })
  it("rejects missing ratios, duplicate or future sources, wrong dimensions and invalid routing", () => {
    for (const config of [
      { compress_ratios: [0] },
      { kv_source_layer_ids: [8, 14, 20] },
      { index_source_layer_ids: [2, 2, 14, 20] },
      {
        kv_source_layer_ids: [2, 8, 20],
        index_source_layer_ids: [2, 8, 14, 20, 24],
        engram_layer_ids: [40, 41],
      },
      { kv_source_layer_ids: [2, 8, 14], candidate_source_layer_id: 14 },
      { num_key_value_heads: 3 },
      { num_experts_per_tok: 385 },
    ]) {
      expect(() => compile({ ...facts[0], config: { ...facts[0].config, ...config } })).toThrow()
    }
  })
  it("handles empty slots, long windows and deterministic routing", () => {
    expect([0, 127, 128, 130].map((n) => windowStart(n, 128))).toEqual([0, 0, 1, 3])
    expect([0, 1, 2, 1048575].map((n) => slots(n, 2))).toEqual([0, 1, 1, 524288])
    for (const m of models)
      for (const l of [...m.layers, ...m.draft]) {
        const ids = exampleExperts(l, 4094)
        expect(new Set(ids).size === l.top && ids.every((id) => id >= 0 && id < l.experts)).toBe(true)
      }
  })
})

describe("operator graphs", () => {
  it("resolves all graphs for both phases to compact valid layouts", () => {
    const layouts = catalog.layouts as Record<string, { nodes: number[][]; lines: string[] }>
    for (const m of models)
      for (const l of [...m.layers, ...m.draft])
        for (const phase of ["decode", "prefill"] as const) {
          const steps = stepsFor(m, l, phase)
          expect(new Set(steps.map((s) => s.id)).size).toBe(steps.length)
          for (const s of steps) {
            const g = graphFor(m, l, s, phase)
            validateGraph(g)
            const out = layouts[layoutKey(g)]
            expect(out.nodes).toHaveLength(g.length)
            expect(out.lines.length).toBe(g.reduce((n, op) => n + Object.keys(op.inputs).length, 0))
            expect(out.nodes.flat().every(Number.isFinite)).toBe(true)
          }
        }
  })
  it("keeps candidate selection upstream of L26 and follows KV separately", () => {
    function ops(n: number) {
      const l = v41.layers[n]
      return graphFor(
        v41,
        l,
        stepsFor(v41, l, "decode").find((s) => s.id === "attn")!,
        "decode",
      )
    }
    expect(
      ops(26)
        .filter((n) => n.sourceLayer != null)
        .map((n) => n.sourceLayer),
    ).toEqual([20, 24])
    expect(ops(26).some((n) => n.id === "index-score")).toBe(false)
    expect(ops(24).find((n) => n.id === "candidates")?.sourceLayer).toBe(20)
    expect(ops(20).some((n) => n.id === "blocks")).toBe(true)
    const g = ops(14)
    g.at(-1)!.inputs.out.shape = "bad"
    expect(() => validateGraph(g)).toThrow("shape")
    g.at(-1)!.inputs.out.node = "missing"
    expect(() => validateGraph(g)).toThrow("port")
  })
  it("separates main input taps, prefill cache writes and the last draft head", () => {
    const [a, b, c] = v41.draft
    const first = stepsFor(v41, a, "prefill")
    expect(first.map((s) => s.id)).toEqual(["taps", "attn"])
    expect(graphFor(v41, a, first[0], "prefill").find((n) => n.id === "cat")?.outputs.out).toEqual("15360")
    expect(stepsFor(v41, b, "prefill").map((s) => s.id)).toEqual(["attn"])
    expect(stepsFor(v41, c, "decode").at(-1)?.id).toBe("head")
    expect(v41.spark).toEqual({ targets: [37, 38, 39], block: 5, rank: 256 })
  })
})

describe("state", () => {
  it("round trips link targets with selected column, token and graph operator", () => {
    for (const m of models)
      for (const l of [...m.layers, ...m.draft]) {
        const r = {
          ...initial(m, l, "decode", "attn", 0),
          op: "norm",
          stream: 0,
          gram: 0,
          tab: 1,
          mask: false,
        }
        expect(parseRoute(models, href(r))).toEqual(r)
      }
    expect(parseRoute(models, "#/bad/layer/999/fake?token=-1&stream=999")).toMatchObject({
      model: "dsv41",
      layer: 14,
      stream: 2,
      token: 4094,
    })
  })
  it("prioritizes the HBM path, treats missing profiles as unknown", () => {
    expect(gate({ ...defaults, device: "A3", hbm: "yes", rotated: "yes" })).toBe("hbm_engram_gate")
    expect(gate({ ...defaults, device: "A3", hbm: "no", rotated: "yes" })).toBe("fused_engram_gate_a3")
    expect(gate({ ...defaults, device: "A5", hbm: "no", rotated: "no" })).toBe("fused_engram_gate")
    expect(gate({ ...defaults, device: "A5", rotated: "no" })).toContain("HBM")
  })
  it.each(sources.examples.megaMhc)("fusion $from → $to with $guards", (ex) => {
    const s: Scenario =
      ex.guards === "unknown"
        ? defaults
        : {
            ...defaults,
            bf16: ex.guards === "pass" ? "yes" : "no",
            device: "A5",
            cube: "yes",
            gemm: "yes",
            masked: "no",
            local: "no",
          }
    expect(mega(v41, ex.from, ex.to, s).status).toBe(ex.expected)
  })
})

import { metrics } from "../src/domain/metrics"
import { parseScenario } from "../src/domain/navigation"
it("counts memory tables and logical expert matrices without multiplying shared weights", () => {
  const memory = v41.layers.reduce(
    (n, l) => n + (metrics(v41, l, stepsFor(v41, l, "decode")[0])?.title === "记忆表" ? l.memory! * 256 : 0),
    0,
  )
  expect(memory).toEqual(196613849600)
  const l = v41.layers[14]
  const ffn = stepsFor(v41, l, "decode").find((s) => s.id === "ffn")!
  expect(metrics(v41, l, ffn)).toMatchObject({ total: 385 * 3 * 5120 * 2304, active: 7 * 3 * 5120 * 2304 })
})
it("restores example links and hardware conditions", () => {
  const url = "#/dsv41/layer/14/engram?view=fusion&target=a5&phase=decode"
  expect(parseRoute(models, url)).toMatchObject({ step: "memory", tab: 2 })
  const scenario = { ...parseScenario(url), hbm: "no", rotated: "no" } as const
  expect(gate(parseScenario(href(parseRoute(models, url), scenario)))).toBe("fused_engram_gate")
})
