import { describe, expect, it } from "vitest"
import { entryById, models } from "../src/domain/catalog"
import { graphFor } from "../src/domain/graph"
import { nodeFormula } from "../src/domain/mechanisms/formulas"
import { nodeRole, nodeNote, inputProducer } from "../src/domain/mechanisms/operatorDetails"
import { stepsFor, type StepId } from "../src/domain/steps"

function graph(id: string, index: number, part: StepId) {
  const { m } = entryById.get(id)!
  const l = m.layers[index]
  const step = stepsFor(m, l, "decode").find((s) => s.id === part)!
  const ops = Object.fromEntries(graphFor(m, l, step, "decode").map((o) => [o.id, o]))
  return { ops, source: (id: string) => inputProducer(m, l, step, ops[id], "decode") }
}

describe("operator details", () => {
  it("explains all operations and resolves producer shapes across the catalog", () => {
    const issues = new Set<string>()
    for (const m of models)
      for (const l of [...m.layers, ...m.draft])
        for (const phase of l.draft ? (["prefill", "decode"] as const) : (["decode"] as const)) {
          for (const step of stepsFor(m, l, phase))
            for (const op of graphFor(m, l, step, phase)) {
              const role = nodeRole(op)
              const key = `${m.id} ${step.id}.${op.id} ${role}`
              if (!nodeFormula(op, m.streams > 1)) {
                if (!["input", "carried", "boundary", "cache", "reference"].includes(role)) issues.add(key)
                if (!nodeNote(m, l, step, op) && op.sourceLayer === undefined)
                  issues.add("no explanation " + key)
              }
              const prev = inputProducer(m, l, step, op, phase)
              if (prev && op.id !== "stored-blocks" && op.outputs.out !== prev.op.outputs.out)
                issues.add("shape " + key)
              if (op.id === "norm" && role === "input" && !prev) issues.add("missing readout " + key)
              if (role === "carried" && (l.index || step.id === "mix") && prev?.op.id !== "next")
                issues.add("missing pre " + key)
            }
        }
    expect([...issues]).toEqual([])
  })
  it("follows delayed coefficients and retains the initial condition", () => {
    expect(graph("dsv41", 14, "read").source("pre")).toMatchObject({
      layer: { index: 13 },
      step: { id: "write" },
      op: { id: "next" },
    })
    expect(graph("dsv41", 14, "mix").source("pre")).toMatchObject({
      layer: { index: 14 },
      step: { id: "inject" },
      op: { id: "next" },
    })
    expect(graph("dsv41", 0, "read").source("pre")).toBeUndefined()
    expect(graph("dsv4", 3, "read").ops.pre.formula).toContain("\\sigma")
    expect(graph("dsv4", 3, "inject").ops.weight.formula).toContain("2\\sigma")
    expect(graph("dsv41", 14, "read").source("x")?.op.id).toBe("update")
    expect(graph("kimi-k3", 3, "read").source("stored-blocks")?.op.id).toBe("store")
  })
  it("distinguishes V4 hash lookup, bias selection, grouped V3.2 and shared experts", () => {
    const { ops } = graph("dsv4", 3, "ffn")
    expect(ops.router.formula).toContain("softplus")
    expect(ops.top.formula).toContain("s+b")
    expect(ops.weights.formula).not.toContain("s+b")
    expect(ops.up.formula).toContain("clip")
    expect(graph("dsv4", 0, "ffn").ops.table.inputs.token.node).toBe("token")
    const v32 = graph("dsv32", 3, "ffn").ops
    expect(v32.router.formula).toContain("sigma")
    expect(v32.top.formula).toContain("Top2")
    expect(v32.top.formula).toContain("TopK}_{4}")
    expect(graph("kimi-k3", 3, "ffn").ops.shared.formula).toContain("\\sum")
    expect(graph("qwen35-moe", 0, "ffn").ops.shared.formula).toContain("\\sigma")
  })
})
