import { poolBudget } from "../src/domain/mechanisms/hunyuan"
import { overviewLayout } from "../src/domain/panorama"
import temml from "temml"
import { nodeFormula } from "../src/domain/mechanisms/formulas"
import { describe, it, expect } from "vitest"
import { loadFacts, parseSnapshot, manifest } from "../scripts/sources"
import sources from "../docs/sources.json"
import { compile } from "../scripts/models"
import { stepsFor } from "../src/domain/steps"
import { metrics } from "../src/domain/metrics"
import { exampleExperts, hf, slots, windowStart } from "../src/domain/model"
import { graphFor, layoutKey, validateGraph, size, type Layout } from "../src/domain/graph"
import { initial, parseRoute, href } from "../src/domain/navigation"
import { boundaries, operatorFusion } from "../src/domain/fusion"
import { models as restored } from "../src/domain/catalog"
import catalog from "../src/generated/catalog.json"
import layoutData from "../src/generated/layouts.json"

const facts = await loadFacts()
const models = facts.map(compile)
const [v41, v4, v32, dense, moe, hybrid] = models
describe("loop and hybrid text backbones", () => {
  const get = (id: string) => models.find((m) => m.id === id)!
  function inspect(id: string, i: number, step: string) {
    const m = get(id),
      l = m.layers[i],
      s = stepsFor(m, l, "decode").find((s) => s.id === step)!
    return {
      s,
      ops: Object.fromEntries(graphFor(m, l, s, "decode").map((op) => [op.id, op])),
      counts: metrics(m, l, s),
    }
  }
  it("maps Tencent HY text backbones without mixing GQA, shared DSA and IndexPool", () => {
    const hy = models.filter((m) => m.name.startsWith("tencent/"))
    expect(hy).toHaveLength(9)
    for (const m of hy) {
      const { id, layers } = m
      expect(layers[0].experts).toBe(0)
      if (m.modelType === "hy_v3") {
        expect(layers).toHaveLength(80)
        expect(layers[1]).toMatchObject({ attention: "GQA", experts: 192, top: 8, shared: 1 })
        expect(inspect(id, 1, "attn").ops.kv.inputs.k.node).toBe("Knorm")
        continue
      }
      expect(inspect(id, 1, "read").counts?.total).toBe(4 * m.dim * 8)
      const write = inspect(id, 1, "inject").ops
      expect(write.sum.inputs.residual.node).toBe("x")
      expect(write.comb).toBeUndefined()
      expect(inspect(id, 1, "attn").ops.softmax.inputs.sink.node).toBe("sink")
      if (!m.hy4?.flash) {
        expect(layers).toHaveLength(78)
        expect(layers.slice(0, 6).map((l) => l.selection)).toEqual([0, 1, 1, 1, 1, 5])
        const { ops } = inspect(id, 3, "attn")
        expect(ops.topk.sourceLayer).toBe(1)
        expect(ops.kv.inputs.h.node).toBe("norm")
        expect(ops["index-score"]).toBeUndefined()
        continue
      }
      expect(layers).toHaveLength(42)
      expect(layers.filter((l) => l.attention === "DSA")).toHaveLength(12)
      expect(layers.filter((l) => l.memory).map((l) => l.index)).toEqual([1, 11, 21, 31])
      expect(inspect(id, 1, "memory").ops.update.inputs.gate.node).toBe("offset")
      expect(inspect(id, 1, "attn").ops.expand.inputs.top.node).toBe("topk")
      expect(inspect(id, 2, "attn").ops.q.outputs.out).toBe("64 \\times 256")
      expect(inspect(id, 2, "attn").ops.pool).toBeUndefined()
      expect(poolBudget(m.hy4.flash.pool, 4095)).toEqual({ history: 511, tail: 4, visible: 2048 })
      expect(poolBudget(m.hy4.flash.pool, 4096).visible).toBe(2045)
      const { ops, counts } = inspect(id, 1, "ffn")
      expect(ops["latent-out"].inputs.x.node).toBe("aggregate")
      expect(ops["post-norm"].inputs.result.node).toBe("sum")
      expect(counts?.active).toBe(3 * 1536 * (16 * 1536 + 3072) + 2 * 3072 * 1536)
    }
  })
  it("keeps physical GLM layer numbers and reuses sparse positions in the second pass", () => {
    const m = get("glm54")
    expect(m.loop).toEqual({ start: 26, length: 28, cycles: 2, window: 128 })
    expect(m.layers).toHaveLength(78)
    for (const i of [25, 54]) expect(inspect(m.id, i, "attn").ops.joint).toBeUndefined()
    for (const i of [26, 27, 53]) {
      const { ops } = inspect(m.id, i, "attn")
      expect(ops.saved.inputs.indices.node).toBe("topk")
      expect(ops.banks.inputs.local.node).toBe("pass-window")
      expect(ops["pass-score"].inputs.query.node).toBe("pass-q")
      expect(ops.joint.inputs.scores.node).toBe("pass-score")
    }
    expect(inspect(m.id, 27, "attn").ops.topk.sourceLayer).toBe(26)
  })
  it.each([
    ["kimi-k3", "MLA"],
    ["kimi-k31-pro", "DSA"],
  ])("%s maps one-based schedules, NoPE and block residuals", (id, kind) => {
    const m = get(id)
    expect(m.layers.filter((l) => l.attention === "KDA")).toHaveLength(69)
    expect(m.layers.filter((l) => l.attention === kind)).toHaveLength(24)
    expect(m.layers.slice(-2).map((l) => l.attention)).toEqual([kind, kind])
    expect(inspect(id, 0, "attn").s.rows).toContainEqual(["逐通道衰减", "96 \\times 128"])
    const { ops } = inspect(id, 3, "attn")
    expect(ops["q-nope"].kind).toBe("projection")
    expect(ops.kv.outputs.out).toBe("576")
    expect(!!ops.topk).toBe(kind === "DSA")
    expect(ops.out.inputs.out.node).toBe("output-gate")
    expect(inspect(id, 12, "read").ops["stored-blocks"].outputs.out).toBe("1 \\times 7168")
    expect(inspect(id, 12, "mix").ops["stored-blocks"].outputs.out).toBe("2 \\times 7168")
    expect(inspect(id, 12, "inject").ops.store).toBeDefined()
    const ffn = inspect(id, 1, "ffn")
    expect(ffn.ops.down.outputs.out).toBe("3584")
    expect(ffn.ops.shared.outputs.out).toBe("7168")
    expect(ffn.ops.sum.inputs.routed.node).toBe("latent-out")
    expect(ffn.counts).toMatchObject({ total: 29_778_509_824, active: 711_983_104 })
    expect(ffn.ops["latent-in"].formula).toContain("P_d")
    expect(ffn.ops["latent-out"].formula).toContain("P_u")
    expect(ffn.s.formula).toContain("P_d")
    expect(inspect(id, 0, "ffn").counts?.total).toBe(3 * m.dim * m.layers[0].intermediate)
    if (kind === "DSA") {
      expect(ops["index-norm"].inputs.x.node).toBe("index-key")
      expect(ops["index-norm"].formula).toContain("+b")
      expect(ops["index-score"].inputs.key.node).toBe("index-norm")
    } else expect(ops["index-norm"]).toBeUndefined()
  })
  it("keeps the Kimi K2 dense prefix and causal MLA independent of K3", () => {
    const m = get("kimi-k26")
    expect(m.layers.every((l) => l.attention === "MLA")).toBe(true)
    expect(m.layers[0].experts).toBe(0)
    expect(m.layers[1]).toMatchObject({ experts: 384, top: 8, shared: 1 })
    expect(m.rope).toBe(64)
  })
})
describe("model plans", () => {
  it("links pinned sources without inventing an upstream revision for archives", () => {
    expect(hf(v41)).toBe(`https://huggingface.co/${v41.name}/blob/${v41.rev}/`)
    expect(hf({ ...v41, rev: undefined })).toBeNull()
  })
  it("rejects a changed snapshot or a mismatched text architecture", async () => {
    const [source] = await manifest()
    expect(() => parseSnapshot(source, Buffer.from("{}"))).toThrow(/SHA-256/)
    expect(() => compile({ ...facts[0], modelType: "qwen3" })).toThrow(/model type mismatch/)
  })
  it("compiles the reviewed snapshots without speculative layers leaking into the backbone", () => {
    expect(models.map((m) => m.layers.length)).toEqual(facts.map((f) => f.config.num_hidden_layers))
    expect(models.filter((m) => m.draft.length).map((m) => [m.id, m.draft.length])).toEqual([
      ["dsv41", 3],
      ["dsv41-base", 3],
      ["dsv41-1017", 3],
    ])
    expect(restored).toEqual(models)
    expect(catalog.layerTypes.length).toBeLessThan(models.flatMap((m) => m.layers).length)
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
      { kv_source_layer_ids: [2, 8, 14, 20, 24] },
      { num_key_value_heads: 3 },
      { num_experts_per_tok: 385 },
    ]) {
      expect(() => compile({ ...facts[0], config: { ...facts[0].config, ...config } })).toThrow()
    }
  })
  it("lays out every backbone in order without depending on the model name", () => {
    for (const m of models)
      for (const width of [310, 370, 740, 1230, 1380]) {
        const g = overviewLayout(m, width)
        expect(overviewLayout({ ...m, id: "unseen", name: "other" }, width)).toEqual(g)
        const rows = g.bands.flatMap((b) => b.lines)
        expect(rows.flat().map((p) => p.l.index)).toEqual(m.layers.map((l) => l.index))
        expect(new Set(g.tiles.map((t) => t.w)).size).toBe(1)
        const sequence = ["embedding", ...m.layers.map((l) => "L" + l.index), "norm", "head", "logits"]
        expect(g.paths.map((e) => [e.from, e.to])).toEqual(
          sequence.slice(1).map((to, i) => [sequence[i], to]),
        )
        expect(g.paths.every((e) => !e.d.includes("NaN"))).toBe(true)
        for (const t of g.taps) {
          const node = g.tiles[t.index]
          expect(t.x).toBeLessThan(node.x - node.w / 2)
          expect(t.y).toBe(node.y)
        }
        for (const row of rows) {
          let edge = g.left
          for (const p of row) {
            expect(p.x - p.w / 2).toBeGreaterThanOrEqual(edge - 0.001)
            edge = p.x + p.w / 2
            expect(edge).toBeLessThanOrEqual(g.right + 0.001)
          }
        }
      }
  })
  it("aligns repeated local attention without splitting a shared index group", () => {
    const qwen = models.find((m) => m.id === "qwen4-moe")!
    const rows = overviewLayout(qwen, 1366).bands[0].lines
    expect(rows.map((row) => row.length)).toEqual([8, 8, 8, 8, 8])
    for (const row of rows) expect(row.map((p) => p.l.attention)).toEqual(rows[0].map((p) => p.l.attention))
    const glm = models.find((m) => m.id === "glm53")!
    for (const row of overviewLayout(glm, 1366).bands.flatMap((b) => b.lines)) {
      for (const { l } of row)
        if (l.selection !== null && l.selection >= 6)
          expect(row.some((p) => p.l.index === l.selection)).toBe(true)
    }
  })
  it("distinguishes normalization, dense prefixes and shared routing on grouped attention", () => {
    const mini = models.find((m) => m.id === "minimax-m2")!
    const glm = models.find((m) => m.id === "glm45-air")!
    function nodes(m: typeof mini) {
      const l = m.layers[0]
      return graphFor(
        m,
        l,
        stepsFor(m, l, "decode").find((s) => s.id === "attn")!,
        "decode",
      ).map((n) => n.id)
    }
    expect(mini).toMatchObject({ qkNorm: "layer", router: "sigmoid", rope: 64 })
    expect(mini.layers).toHaveLength(62)
    expect(mini.layers.every((l) => l.experts === 256 && l.top === 8 && !l.shared)).toBe(true)
    expect(glm).toMatchObject({ qkNorm: "none", qkvBias: true, rope: 64 })
    expect(glm.layers).toHaveLength(46)
    expect(glm.layers[0]).toMatchObject({ experts: 0, intermediate: 10944 })
    expect(glm.layers[1]).toMatchObject({ experts: 128, top: 8, shared: 1 })
    for (const id of ["Qnorm", "Knorm"]) {
      expect(nodes(mini)).toContain(id)
      expect(nodes(glm)).not.toContain(id)
    }
  })
  it("reads the published sparse schedules and keeps distinct residual algorithms", () => {
    const [glm, mini, q4] = models.slice(8)
    function ops(m: typeof glm, i: number, id: string) {
      const layer = m.layers[i]
      return graphFor(
        m,
        layer,
        stepsFor(m, layer, "decode").find((s) => s.id === id)!,
        "decode",
      )
    }
    expect(glm.layers.slice(0, 8).map((l) => l.selection)).toEqual([0, 1, 2, 2, 2, 2, 6, 6])
    expect(glm.layers[77]).toMatchObject({ kv: null, selection: 74, experts: 256 })
    expect(ops(glm, 3, "attn").find((o) => o.id === "topk")?.sourceLayer).toBe(2)
    expect(ops(glm, 3, "attn").some((o) => o.id === "index-score")).toBe(false)
    expect(ops(glm, 6, "attn").some((o) => o.id === "index-score")).toBe(true)
    expect(mini.layers.every((l) => l.attention === "MSA")).toBe(true)
    expect(mini.layers[2].experts).toBe(0)
    expect(mini.layers[3]).toMatchObject({ experts: 128, top: 4, shared: 1 })
    expect(mini).toMatchObject({ budget: 16, blockSize: 128 })
    expect(q4.layers.filter((l) => l.ple).map((l) => l.index)).toEqual([1])
    expect(q4.layers.filter((l) => l.attention === "QSA")).toHaveLength(10)
    expect(ops(q4, 3, "attn").map((n) => n.id)).toEqual(
      expect.arrayContaining(["topk", "output-gate", "visible"]),
    )
    expect(ops(q4, 1, "write").some((n) => n.id === "comb")).toBe(false)
    expect(ops(q4, 1, "memory").some((n) => n.id === "ple-conv")).toBe(true)
  })
  it("resolves version-specific schedules and preserves previous links", () => {
    const get = (id: string) => models.find((m) => m.id === id)!
    for (const id of ["glm5", "glm51"])
      expect(get(id).layers.every((l) => l.attention === "DSA" && l.selection === null)).toBe(true)
    expect(get("glm52").layers[3].selection).toBe(2)
    const lite = get("glm47-flash")
    expect(lite.layers[0]).toMatchObject({ attention: "MLA", experts: 0 })
    expect(lite.layers[1].experts).toBe(64)
    expect(
      graphFor(
        lite,
        lite.layers[0],
        stepsFor(lite, lite.layers[0], "decode").find((s) => s.id === "attn")!,
        "decode",
      ).some((o) => o.id === "topk"),
    ).toBe(false)
    expect(
      get("minimax-m3")
        .layers.slice(0, 4)
        .map((l) => l.attention),
    ).toEqual(["GQA", "GQA", "GQA", "MSA"])
    for (const id of ["qwen35-27b", "qwen36-27b", "qwen38-27b"])
      expect(get(id).layers.every((l) => !l.experts && !l.shared)).toBe(true)
    expect(get("qwen3-next").layers.filter((l) => l.attention === "GQA")).toHaveLength(12)
    expect(get("qwen38-next").layers[3].attention).toBe("QSA")
    expect(get("qwen38-moe").layers[3]).toMatchObject({ attention: "GQA", top: 10, experts: 512 })
    for (const model of models)
      expect(parseRoute(models, href({ ...initial(model, model.layers[0]), view: "model" })).model).toBe(
        model.id,
      )
    for (const id of ["dsv41-base", "dsv41-1017"]) {
      const m = get(id),
        l = m.layers[14]
      expect(stepsFor(m, l, "decode")).toEqual(stepsFor(v41, v41.layers[14], "decode"))
      expect(boundaries(m, l, "read")).toEqual(boundaries(v41, v41.layers[14], "read"))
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
    const layouts = layoutData as Record<string, { nodes: number[][]; lines: string[] }>
    for (const m of models)
      for (const l of [...m.layers, ...m.draft])
        for (const phase of ["decode", "prefill"] as const) {
          const steps = stepsFor(m, l, phase)
          expect(new Set(steps.map((s) => s.id)).size).toBe(steps.length)
          for (const s of steps) {
            const g = graphFor(m, l, s, phase)
            validateGraph(g)
            if (g.some((op) => !op.kind || /[一-龥]/.test(op.name)))
              throw Error("Invalid operator label or kind: " + m.id + " " + g.map((op) => op.name))
            const out = layouts[layoutKey(g)]
            expect(out.nodes).toHaveLength(g.length)
            expect(out.lines.length).toBe(g.reduce((n, op) => n + Object.keys(op.inputs).length, 0))
            expect(out.nodes.flat().every(Number.isFinite)).toBe(true)
          }
        }
  })
  it("keeps paper operators separate and routes wires around unrelated figures", () => {
    const layouts = layoutData as unknown as Record<string, Layout>
    for (const [key, layout] of Object.entries(layouts)) {
      // Readout uses its own fixed bands. All other current mechanisms have a drawing.
      if (key.endsWith("norm:reduce") || key === "x:;norm:x") continue
      expect(layout.paper, key).toBe(true)
      const ids = key.split(";").map((entry) => entry.split(":")[0])
      const edges = key.split(";").flatMap((entry) => {
        const [to, inputs] = entry.split(":")
        return inputs ? inputs.split(",").map((from) => [from, to]) : []
      })
      layout.nodes.forEach(([x, y], i) => {
        const name = ids[i]
        expect(
          x >= 0 && y >= 0 && x + size.width <= layout.width && y + size.height <= layout.height,
          name,
        ).toBe(true)
        for (const [u, v] of layout.nodes.slice(i + 1))
          expect(Math.abs(x - u) >= size.width || Math.abs(y - v) >= size.height, name).toBe(true)
        layout.lines.forEach((path, j) => {
          if (edges[j].includes(name)) return
          const points = path
            .slice(1)
            .split("L")
            .map((pair) => pair.split(" ").map(Number))
          for (let k = 1; k < points.length; k++) {
            const [a, b] = points[k - 1],
              [c, d] = points[k]
            // Ignore transparent padding at the sides of each hit target.
            const crosses =
              Math.max(a, c) > x + 7 &&
              Math.min(a, c) < x + size.width - 7 &&
              Math.max(b, d) > y + 1 &&
              Math.min(b, d) < y + size.height - 1
            if (crosses) throw Error(`${edges[j].join(" -> ")} crosses ${name} in ${key}`)
          }
        })
      })
    }
  })
  it("keeps expert shapes and routing consistent at group boundaries", () => {
    for (const [id, layer] of [
      ["qwen4-moe", 34],
      ["dsv41", 14],
      ["glm53", 6],
      ["minimax-m31-flash", 3],
    ] as const) {
      const m = restored.find((m) => m.id === id)!,
        l = m.layers[layer]
      const step = stepsFor(m, l, "decode").find((s) => s.id === "ffn")!
      const ops = graphFor(m, l, step, "decode")
      const g = Object.fromEntries(ops.map((op) => [op.id, op]))
      expect(g.dispatch.inputs.indices.node).toEqual(l.hash ? "table" : "top")
      expect(g.gate.inputs.h.node).toBe("dispatch")
      expect(g.up.inputs.h.node).toBe("dispatch")
      expect(g.down.outputs.out).toBe(String(m.dim))
      expect(g.down.repeat?.count).toBe(l.top)
      expect(g.aggregate.inputs.expert.shape).toBe(String.raw`${l.top} \times ${m.dim}`)
      expect(g.aggregate.inputs.weights.shape).toBe(String(l.top))
      expect(g.aggregate.outputs.out).toBe(String(m.dim))
      expect(g.mul.kind).toBe("elementwise")
      expect(g.aggregate.kind).toBe("weighted")
      g.aggregate.inputs.expert.shape = String(m.dim)
      expect(() => validateGraph(ops)).toThrow("shape")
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

          tab: 1,
        }
        expect(parseRoute(models, href(r))).toEqual(r)
        const extra = { ...r, stream: 0, gram: 0, mask: false }
        expect(href(extra)).toBe(href(r))
      }
    expect(parseRoute(models, "#/bad/layer/999/fake?token=-1&stream=999")).toMatchObject({
      model: "dsv41",
      layer: 14,
      stream: 2,
      token: 4094,
    })
  })
  it.each(sources.examples.megaMhc)("checks the structure at $from → $to", ({ from, to, blocked }) => {
    const incoming = from === to ? "mix" : "read"
    const outgoing = from === to ? "inject" : "write"
    const [edge] = boundaries(v41, v41.layers[to], incoming)
    expect(edge).toMatchObject({ from, to })
    expect(Boolean(edge.blocker)).toBe(blocked)
    expect(boundaries(v41, v41.layers[from], outgoing)).toEqual([edge])
    for (const [l, step] of [
      [to, incoming],
      [from, outgoing],
    ] as const) {
      const overlay = operatorFusion(v41, v41.layers[l], step)!
      expect(overlay.members.length === 0).toBe(blocked)
      if (blocked) expect(overlay.text).toContain("Engram")
    }
  })
  it("only annotates adjacent mHC boundaries across the catalog", () => {
    for (const model of models) {
      for (const l of [...model.layers, ...model.draft]) {
        const attn = boundaries(model, l, "attn")
        const ffn = boundaries(model, l, "ffn")
        if (!model.flash || l.draft) {
          if (attn.length || ffn.length || operatorFusion(model, l, "memory")) throw Error(model.id)
          continue
        }
        const i = l.index
        expect(attn.map((b) => b.from)).toEqual(i ? [i - 1, i] : [i])
        expect(ffn.map((b) => b.to)).toEqual(model.layers[i + 1] ? [i, i + 1] : [i])
        expect(attn.some((b) => !!b.blocker)).toBe(i > 0 && !!l.memory)
        expect(!!operatorFusion(model, l, "memory")).toBe(!!l.memory)
        expect(operatorFusion(model, l, "attn")).toBeUndefined()
        expect(operatorFusion(model, l, "ffn")).toBeUndefined()
      }
    }
  })
  it("does not mark unsupported shapes as fusion candidates", () => {
    for (const change of [{ streams: 2 }, { dim: 1025 }, { iterations: 0 }]) {
      const m = { ...v41, ...change }
      expect(boundaries(m, m.layers[4], "ffn").every((b) => b.blocker)).toBe(true)
    }
  })
})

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
it("preserves legacy fusion destinations without hardware assumptions", () => {
  const url =
    "#/dsv41/layer/14/engram?view=fusion&target=a5&phase=decode&device=A3&hbm=no&rotated=yes&cube=yes&bf16=yes&gemm=yes&local=no&masked=yes&gram=2&op=gate"
  expect(href(parseRoute(models, url))).toBe("#/dsv41/layer/14/memory?tab=2&gram=2&op=gate")
})
describe("architecture navigation", () => {
  it("enters home by default and preserves explicit overview, layer and module links", () => {
    expect(parseRoute(models, "").view).toBe("home")
    expect(parseRoute(models, "#/").view).toBe("home")
    expect(href(parseRoute(models, ""))).toBe("#/")
    for (const [hash, view] of [
      ["#/", "home"],
      ["#/dsv41", "model"],
      ["#/dsv41/layer/14", "layer"],
      ["#/dsv41/dspark/2", "layer"],
      ["#/qwen3-8b/layer/0/read", "module"],
      ["#/dsv41/layer/14/engram", "module"],
    ]) {
      const r = parseRoute(models, hash)
      expect(r.view).toBe(view)
      expect(parseRoute(models, href(r))).toEqual(r)
    }
  })
  it("renders every distinct module and operator formula with native MathML", () => {
    const expressions = new Set<string>()
    for (const m of models)
      for (const l of [...m.layers, ...m.draft])
        for (const mode of ["prefill", "decode"] as const) {
          for (const s of stepsFor(m, l, mode)) {
            expressions.add(s.formula)
            for (const op of graphFor(m, l, s, mode)) {
              const tex = nodeFormula(op, m.streams > 1)
              if (tex) expressions.add(tex)
            }
          }
        }
    for (const tex of expressions)
      expect(temml.renderToString(tex, { throwOnError: true })).toContain("<math")
  })
})
