import { flowDimensions } from "../src/ui/attention-lab/flow/dimensions"
import type { SpineArch } from "../src/ui/attention-lab/flow/spec"
import { describe, expect, it } from "vitest"
import temml from "temml"
import { graphFor } from "../src/domain/graph"
import { attention } from "../src/domain/mechanisms/attention"
import { models } from "../src/domain/catalog"
import { queryBounds, computeBudget } from "../src/domain/attention-lab/budget"
import { parseLabRoute, sceneForLayer } from "../src/domain/attention-lab/scenes"
import {
  moduleStage,
  modulePath,
  buildArchSpec,
  estimateSpecKvBytes,
  spineArchForScene,
} from "../src/ui/attention-lab/flow/spec"

function bound(id: string, index: number) {
  const m = models.find((m) => m.id === id)!
  const l = m.layers[index]
  return buildArchSpec(spineArchForScene(sceneForLayer(l)), m, l, true, "decode")
}

describe("bound attention diagrams", () => {
  it("distinguishes V4 Flash from Pro and HCA from CSA", () => {
    expect(bound("dsv4", 6)).toMatchObject({
      woGroups: 8,
      woRank: 1024,
      woFactorizedM: 67.108864,
      woSavingPct: 50,
    })
    const hca = bound("dsv4-pro", 0)
    expect(hca).toMatchObject({ woGroups: 16, hca: true, topK: 0 })
    expect(JSON.stringify(hca.steps)).not.toContain("Top-")
  })
  it("reads the actual sharing chain rather than adding offsets", () => {
    expect(bound("dsv41", 14).steps[0].caption).not.toContain("解码器")
    expect(bound("dsv41", 26).steps[0].caption).toContain("编码器末层 L19")
    expect(bound("dsv41", 14)).toMatchObject({
      ownerLayer: 14,
      reindexLayer: null,
      reuseLayer: 15,
      candidatePoolSize: 0,
    })
    expect(bound("dsv41", 18)).toMatchObject({ ownerLayer: 14, reindexLayer: null, reuseLayer: 18 })
    expect(bound("dsv41", 26)).toMatchObject({
      ownerLayer: 20,
      reindexLayer: 24,
      reuseLayer: 26,
      candidatePoolSize: 16384,
    })
    expect(bound("dsv41", 36)).toMatchObject({ ownerLayer: 20, reindexLayer: 36, reuseLayer: 37 })
  })
  it("resolves every bound step to a local operator or its actual producer", () => {
    expect(bound("dsv41", 15).steps[1].sourceLayer).toBe(14)
    expect(bound("dsv41", 26).steps[1].sourceLayer).toBe(20)
    const missing: string[] = []
    for (const m of models) {
      const nodes = m.layers.map(
        (l) => new Set(graphFor(m, l, attention(m, l, "decode"), "decode").map((op) => op.id)),
      )
      for (const l of m.layers)
        for (const step of bound(m.id, l.index).steps) {
          const target = nodes[step.sourceLayer ?? l.index]
          if (!step.opIds.some((id) => target?.has(id))) missing.push(`${m.id} L${l.index} ${step.id}`)
        }
    }
    expect(missing).toEqual([])
  })
  it("follows the layer doing the work for KV writes, block publishing and reindexing", () => {
    expect(bound("dsv41", 16).steps[0].sourceLayer).toBe(14)
    expect(bound("dsv41", 24).steps[1].sourceLayer).toBe(20)
    expect(bound("dsv41", 26).steps[2].sourceLayer).toBe(24)
    expect(bound("dsv41", 24).steps[2].sourceLayer).toBeUndefined()
  })
  it("round trips module paths and resolves operator focus within each bound diagram", () => {
    for (const m of models)
      for (const l of m.layers) {
        const spec = bound(m.id, l.index)
        for (const path of l.attention === "SWA" || l.attention === "GQA" ? [0] : [0, 1]) {
          const index = moduleStage(spec, path)!
          expect(modulePath(m, l, spec.steps[index].id)).toBe(path)
        }
        const nodes = graphFor(m, l, attention(m, l, "decode"), "decode")
        for (const node of nodes) {
          const index = moduleStage(spec, 0, node.id)!
          if (!spec.steps[index].opIds.includes(node.id))
            throw new Error(`${m.id} L${l.index} ${node.id} has no matching step`)
        }
      }
  })
  it("agrees on query bounds for a shared layer, both loop passes and the draft block", () => {
    const bounds = (id: string, index: number, length: number, draft = false) => {
      const m = models.find((x) => x.id === id)!
      const l = (draft ? m.draft : m.layers)[index]
      return queryBounds({ m, l, scene: sceneForLayer(l) }, length)
    }
    expect(bounds("dsv41-1017", 3, 1026)).toMatchObject({
      heads: 64,
      first: 640,
      budget: { longEntries: 513 },
    })
    expect(bounds("glm54", 26, 129)).toMatchObject({ first: 129, second: 257 })
    expect(bounds("dsv41", 0, 129, true)).toMatchObject({ first: 133 })
  })
  it("separates GLM paired execution slots from neighbouring single-pass layers", () => {
    const m = models.find((m) => m.id === "glm54")!
    for (const i of [25, 26, 27, 53, 54]) {
      const l = m.layers[i],
        spec = bound(m.id, i)
      const loop = i >= 26 && i <= 53
      expect(spec.steps.length).toBe(loop ? 5 : 4)
      expect(spec.steps.at(-1)?.opIds[0]).toBe(loop ? "joint" : "out")
      expect(spec.steps.find((s) => s.opIds.includes("pass-out"))?.id).toBe(loop ? "loop" : undefined)
      for (const n of [1, 128, 129, 4095]) {
        const memory = computeBudget({ scene: "dsa", m, l }, n)
        const extra = loop ? Math.min(128, n) : 0
        expect(memory.storageBytes).toBe((n + extra) * (m.kvRank + m.rope) * 2)
        expect(estimateSpecKvBytes(spec, n)).toBe(memory.storageBytes)
        expect(memory.mainReadUpperBound).toBe(Math.min(n, m.budget) + extra)
      }
    }
    expect(bound("glm54", 27).indexSource).toBe(26)
  })
  it("distinguishes block, head and state units", () => {
    expect(bound("minimax-m31-flash", 0)).toMatchObject({ topBlocks: 16, blockSize: 128 })
    expect(bound("qwen35-27b", 0)).toMatchObject({ qHeads: 16, stateHeads: 48, headDim: 128, vHeadDim: 128 })
    for (const [id, attention, expected] of [
      ["kimi-k31-pro", "DSA", { noPE: true, ropeDim: 0, keyWidth: 64 }],
      ["hy41-flash", "SWA", { qHeads: 64, archKvPerToken: 576 }],
      ["qwen4-moe", "QSA", { topBlocks: 512, blockSize: 4 }],
    ] as const) {
      const m = models.find((m) => m.id === id)!
      expect(
        bound(
          id,
          m.layers.findIndex((l) => l.attention === attention),
        ),
      ).toMatchObject(expected)
    }
  })
  it("renders all distinct bound step formulas and resolves every named layer", () => {
    const formulas = new Set<string>()
    for (const m of models)
      for (const l of m.layers) {
        const spec = bound(m.id, l.index)
        if (spec.arch === "csa2") {
          expect(spec.ownerLayer).toBe(l.kv)
          if (spec.reindexLayer !== null) expect(m.layers[spec.reindexLayer].candidates).toBe(l.kv)
          if (spec.reuseLayer !== null)
            expect(m.layers[spec.reuseLayer].selection).toBe(spec.reindexLayer ?? l.kv)
        }
        for (const step of spec.steps) formulas.add(step.formulaTex)
        for (const step of buildArchSpec(spec.arch, m, l, true, "prefill").steps)
          formulas.add(step.formulaTex)
      }
    for (const tex of formulas) {
      expect(tex).not.toMatch(/null|undefined|NaN/)
      expect(temml.renderToString(tex, { throwOnError: true })).toContain("<math")
    }
  })
})

describe("Attention memory and read budgets", () => {
  it("restores tiny context lengths and never exceeds the selected layer model limit", () => {
    const m = models.find((m) => m.id === "dsv4")!
    const grouped = models.find((model) => model.layers.some((l) => l.attention === "GQA"))!
    const layer = grouped.layers.find((l) => l.attention === "GQA")!
    expect(parseLabRoute(models, `#/lab/${grouped.id}/layer/${layer.index}?kvg=1`)!.lab.kvGroups).toBeNull()
    expect(parseLabRoute(models, "#/lab/heads?kvg=1")!.lab.kvGroups).toBe(1)
    for (const n of [1, 8, 65, 128, m.context, m.context + 1]) {
      expect(parseLabRoute(models, `#/lab/dsv4/layer/6?ctx=${n}`)!.lab.contextLen).toBe(
        Math.min(n, m.context),
      )
    }
  })
  it("shares storage semantics between the model and diagram at layer boundaries", () => {
    for (const m of models) {
      const seen = new Set<string>()
      for (const l of m.layers) {
        const key = [l.attention, l.ratio, l.kv === l.index].join(":")
        if (seen.has(key)) continue
        seen.add(key)
        const scene = sceneForLayer(l)
        const spec = bound(m.id, l.index)
        for (const n of [1, 4095, m.context]) {
          expect(estimateSpecKvBytes(spec, n), `${m.id} L${l.index} @${n}`).toBe(
            computeBudget({ m, l, scene }, n).storageBytes,
          )
        }
      }
    }
  })
  it("includes only currently visible tail positions outside the sparse block budget", () => {
    for (const [id, attention] of [
      ["qwen4-moe", "QSA"],
      ["minimax-m31-flash", "MSA"],
    ]) {
      const m = models.find((m) => m.id === id)!
      const l = m.layers.find((l) => l.attention === attention)!
      const size = m.blockSize!
      const budget = attention === "QSA" ? m.budget : size * m.budget
      for (const n of [0, 1, size - 1]) {
        const b = computeBudget({ m, l, scene: "blocks" }, 2 * budget + n)
        expect(b.mainReadUpperBound).toBe(budget + (n === 0 && attention === "MSA" ? size : n))
      }
    }
  })
})

describe("logical attention shapes", () => {
  const example = (arch: SpineArch) => buildArchSpec(arch, models[0], models[0].layers[0], false, "prefill")
  it("shows extra hidden-state sheets only for multi-token inputs in both MHA and CSA", () => {
    for (const arch of ["mha", "csa"] as const) {
      const spec = example(arch)
      expect(flowDimensions(spec, "prefill", 8, "symbol").sequenceStack).toBe(2)
      expect(flowDimensions(spec, "prefill", 1, "value").sequenceStack).toBe(0)
      expect(flowDimensions(spec, "decode", 8, "value").sequenceStack).toBe(0)
    }
  })
  it("keeps fused weights unbatched and separates new tokens from cached positions", () => {
    const s = example("mha")
    const pre = flowDimensions(s, "prefill", 8, "symbol")
    const step = flowDimensions(s, "decode", 8, "value")
    expect(pre.input.tex).toBe(String.raw`B \times N \times d`)
    expect(pre.q.tex).toBe(String.raw`B \times H_q \times N \times d_k`)
    expect(pre.wv.tex).toBe(String.raw`d \times (H_q \cdot d_v)`)
    expect(pre.wo.tex).toBe(String.raw`(H_q \cdot d_v) \times d`)
    expect(pre.kCache.tex).toBe(pre.k.tex)
    expect(pre.scores.tex).toBe(String.raw`B \times H_q \times N \times N`)
    expect(step.k.tex).toBe(String.raw`1 \times 32 \times 1 \times 128`)
    expect(step.kCache.tex).toBe(String.raw`1 \times 32 \times 8 \times 128`)
    expect(step.scores.tex).toBe(String.raw`1 \times 32 \times 1 \times 8`)
    expect(step.wq.tex).toBe(String.raw`4096 \times 4096`)
    expect(step.wq.shapeTex).toBe(pre.wq.shapeTex)
  })
  it("distinguishes grouped keys, shared latents and the recurrent state", () => {
    const gqa = flowDimensions(example("gqa"), "prefill", 12, "value")
    expect(gqa.kCache.tex).toBe(String.raw`1 \times 8 \times 12 \times 128`)
    expect(gqa.readout.tex).toBe(String.raw`1 \times 32 \times 12 \times 128`)
    const mla = flowDimensions(example("mla"), "decode", 12, "value")
    expect(mla.latentCache.tex).toBe(String.raw`1 \times 12 \times 576`)
    expect(mla.readout.tex).toBe(String.raw`1 \times 128 \times 1 \times 128`)
    expect(mla.q.tex).toBe(String.raw`1 \times 128 \times 1 \times 192`)
    const delta = bound("qwen35-27b", 0)
    expect(flowDimensions(delta, "prefill", 128, "value").state.tex).toBe(
      String.raw`1 \times 48 \times 128 \times 128`,
    )
    expect(flowDimensions(delta, "decode", 1, "symbol").state.tex).toBe(
      String.raw`B \times H_v \times d_k \times d_v`,
    )
  })
  it("limits reads by available history, including zero completed slots and bound overrides", () => {
    const csa = flowDimensions(example("csa"), "decode", 3, "value")
    expect(csa.longCache.tex).toBe(String.raw`1 \times 0 \times 512`)
    expect(csa.scores.tex).toBe(String.raw`1 \times 128 \times 1 \times 3`)
    for (const arch of ["swa", "dsa", "blocks"] as const) {
      expect(flowDimensions(example(arch), "decode", 1, "value").read).toBe(1)
    }
    // CSA2 can read a shared long-range slot and a private window entry for the same position.
    expect(flowDimensions(example("csa2"), "decode", 1, "value").read).toBe(2)
    expect(flowDimensions(bound("glm54", 26), "decode", 129, "value", 257).scores.tex).toMatch(/times 257$/)
  })
})
