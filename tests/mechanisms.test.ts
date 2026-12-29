import { describe, expect, it } from "vitest"
import { models } from "../src/domain/catalog"
import { graphFor, validateGraph } from "../src/domain/graph"
import { attentionPlan } from "../src/domain/mechanisms/attention"
import { activationGate, ffnPlan, ffnWeights, latentSymbols } from "../src/domain/mechanisms/ffn"
import { metrics } from "../src/domain/metrics"
import { residualPlan, type Layer, type Model } from "../src/domain/model"
import { stepsFor, type StepId } from "../src/domain/steps"

const get = (id: string) => models.find((m) => m.id === id)!

function inspect(m: Model, l: Layer, id: StepId) {
  const step = stepsFor(m, l, "decode").find((s) => s.id === id)!
  const graph = graphFor(m, l, step, "decode")
  validateGraph(graph)
  return { step, ops: Object.fromEntries(graph.map((op) => [op.id, op])) }
}

describe("shared mechanism plans", () => {
  it.each(["kimi-k3", "kimi-k31-pro", "hy4-flash", "hy41-flash", "hy4-flash-base"])(
    "keeps %s projection labels, widths and normalization in sync",
    (id) => {
      const m = get(id)
      const l = m.layers.find((l) => l.experts)!
      const plan = ffnPlan(m, l)
      const { step, ops } = inspect(m, l, "ffn")
      expect(plan.kind).toBe("latent")
      expect(step.name).toBe("LatentMoE")
      for (const [node, symbol] of Object.entries(latentSymbols)) {
        expect(ops[node].formula).toContain(symbol)
        expect(step.formula).toContain(symbol)
        expect(ops[node].repeat).toBeUndefined()
      }
      expect(ops["latent-in"].outputs.out).toBe(String(plan.width))
      expect(ops.router.inputs.h.shape).toBe(String(m.dim))
      expect(ops.shared.inputs.h.shape).toBe(String(m.dim))
      expect(ops.aggregate.inputs.expert.shape).toBe(String.raw`${l.top} \times ${plan.width}`)
      expect(ops["latent-out"].inputs.x.node).toBe(plan.preUpNorm ? "latent-norm" : "aggregate")
      expect(!!ops["post-norm"]).toBe(plan.postNorm)
      expect(step.rows).toContainEqual(["路由降维", String.raw`${m.dim} \to ${plan.width}`])
      expect(step.rows).toContainEqual(["汇总后升维", String.raw`${plan.width} \to ${m.dim}`])
      const { total, active, pair } = ffnWeights(m, l)
      expect(pair).toBe(2 * plan.width * m.dim)
      expect(total - active).toBe(3 * plan.width * l.intermediate * (l.experts - l.top))
      expect(metrics(m, l, step)).toMatchObject({ total, active })
      expect(ffnWeights(m, m.layers[0]).pair).toBe(0)
      expect(inspect(m, m.layers[0], "ffn").ops["latent-in"]).toBeUndefined()
    },
  )

  it("separates latent projections from vendor, residual, shared expert and activation choices", () => {
    const m = { ...get("glm54"), ffn: { latent: { width: 1536, preUpNorm: true }, postNorm: true } }
    const l = { ...m.layers[5], shared: 0 }
    const { step, ops } = inspect(m, l, "ffn")
    expect(step.formula).not.toContain("S(x)")
    expect(ops["latent-out"].inputs.x.node).toBe("latent-norm")
    expect(ops["post-norm"].inputs.result.node).toBe("latent-out")
    expect(ops.shared).toBeUndefined()
    expect(ops.activation.name).toBe("SiLU")
    expect(residualPlan(m).kind).toBe("Residual")
  })

  it("uses the configured activation for the dense layer curve and gate operator", () => {
    const m = get("kimi-k31-pro"),
      l = m.layers[0]
    const gate = activationGate(m, l)
    const { step, ops } = inspect(m, l, "ffn")
    expect(step.formula).toContain(gate.formula!)
    expect(ops.activation.formula).toBe(gate.formula)
    expect(gate.evaluate(1000)).toBeCloseTo(m.ffn!.situ!.beta)
    const flash = get("hy41-flash")
    expect(activationGate(flash, flash.layers[1]).evaluate(1000)).toBeLessThanOrEqual(flash.ffn!.routedLimit!)
    expect(activationGate(flash, flash.layers[0]).evaluate(1000)).toBe(1000)
  })

  it("derives indexing budget and head counts for the current physical layer", () => {
    const m = get("hy41-flash")
    const window = m.layers.find((l) => l.attention === "SWA")!,
      sparse = m.layers.find((l) => l.attention === "DSA")!
    expect(attentionPlan(m, window)).toMatchObject({ heads: 64, pool: undefined })
    expect(attentionPlan(m, sparse).pool).toEqual({ size: 4, groups: 512 })
    for (const kind of ["MSA", "QSA"]) {
      const model = models.find((m) => m.layers.some((l) => l.attention === kind))!
      const l = model.layers.find((l) => l.attention === kind)!
      const { step, ops } = inspect(model, l, "attn")
      const blocks = attentionPlan(model, l).blocks
      expect(step.rows).toContainEqual(["Top-K 块数", String(blocks)])
      expect(ops.topk.formula).toContain(String.raw`\leq ${blocks}`)
    }
  })
})
