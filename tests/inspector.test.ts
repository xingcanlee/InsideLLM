import { describe, expect, it } from "vitest"
import { entryById, filterModels, sorted } from "../src/domain/catalog"
import { attention } from "../src/domain/mechanisms/attention"
import { shapeSymbols } from "../src/domain/mechanisms/operators"
import { graphFor, validateGraph } from "../src/domain/graph"
import { metrics } from "../src/domain/metrics"

describe("model discovery and tensor inspection", () => {
  it("shares multi-term search and keeps default order when a view sorts", () => {
    const matches = filterModels("  HY   indexPOOL ", "HY")
    expect(matches).toHaveLength(3)
    expect(filterModels("IndexPool", "Qwen")).toHaveLength(0)
    expect(filterModels("腾讯 IndexPool", "")).toEqual(matches)
    const first = sorted[0]
    filterModels("", "").reverse()
    expect(sorted[0]).toBe(first)
  })
  it("exposes the same grouped output projection for V4 and V4.1 without adding it to draft prefill", () => {
    for (const id of ["dsv4", "dsv4-pro", "dsv41"]) {
      const { m } = entryById.get(id)!
      const l = m.layers.find((l) => l.attention === "CSA" || l.attention === "CSA2")!
      const step = attention(m, l, "decode")
      const { outputGroups: groups, outputRank: rank } = m.spec
      expect(step.rows).toContainEqual(["Wo B", `${groups! * rank!} \\to ${m.dim}`])
      expect(step.rows).toContainEqual(["Top-K", "\\leq " + m.budget])
      const ops = graphFor(m, l, step, "decode")
      validateGraph(ops)
      const group = ops.find((op) => op.id === "wo-a")!
      expect(group.outputs.out).toBe(`${groups} \\times ${rank}`)
      expect(Object.values(group.inputs)[0].node).toBe(m.flash ? "inverse" : "reduce")
      expect(ops.at(-1)?.inputs.out.node).toBe("wo-a")
      expect(metrics(m, l, step)?.total).toBe(rank! * (m.heads * m.width + groups! * m.dim))
    }
    const { m } = entryById.get("dsv41")!
    const draft = m.draft[0]
    expect(metrics(m, draft, attention(m, draft, "prefill"))).toBeNull()
  })
  it("defines only the axes used in the trace, once per axis", () => {
    expect(shapeSymbols(String.raw`H \times (K+W) H`)).toBe(
      "H 为 Q 头数，K 为可见 Key 数，W 为滑窗内有效 Token 数",
    )
    expect(shapeSymbols("4096")).toBe("")
  })
})
