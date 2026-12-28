import { describe, expect, it } from "vitest"
import { entryById, models } from "../src/domain/catalog"
import { graphFor } from "../src/domain/graph"
import { attention } from "../src/domain/mechanisms/attention"
import { nodeFormula } from "../src/domain/mechanisms/formulas"

function graph(id: string, index: number) {
  const { m } = entryById.get(id)!
  const l = m.layers[index]
  return Object.fromEntries(graphFor(m, l, attention(m, l, "decode"), "decode").map((op) => [op.id, op]))
}

describe("attention node equations", () => {
  it("leaves only inputs and pure cache operations without equations", () => {
    const missing = new Set<string>()
    for (const m of models)
      for (const l of m.layers) {
        const ops = graphFor(m, l, attention(m, l, "decode"), "decode")
        for (const op of ops) if (!nodeFormula(op, m.streams > 1)) missing.add(op.kind + "." + op.id)
      }
    expect(missing).toEqual(
      new Set([
        "input.norm",
        "input.state",
        "input.pass-input",
        "cache.kv",
        "cache.pass-window",
        "cache.saved",
      ]),
    )
  })
  it("reads GDN gate activation from the checkpoint and keeps KDA channel decay", () => {
    for (const [id, gate] of [
      ["qwen35-moe", "SiLU"],
      ["qwen38-27b", "SiLU"],
      ["qwen4-moe", "Sigmoid"],
      ["qwen38-next", "Sigmoid"],
      ["kimi-k3", "Sigmoid"],
    ] as const) {
      const { m } = entryById.get(id)!
      expect(attention(m, m.layers[0], "decode").rows).toContainEqual(["输出门激活", gate])
      expect(graph(id, 0).gate.formula).toContain(gate === "Sigmoid" ? "\\sigma" : "SiLU")
    }
    expect(graph("kimi-k3", 0).gates.formula).toContain("diag")
    expect(graph("kimi-k3", 0).gates.formula).toContain("-5")
    expect(graph("qwen4-moe", 0).gates.formula).toContain("softplus")
    expect(graph("qwen4-moe", 0).gates.formula).toContain("\\beta_t=\\sigma")
    expect(graph("qwen4-moe", 0).gates.formula).not.toContain("diag")
  })
  it("separates NoPE, rotation, and the two grouped output graphs", () => {
    const noPE = graph("kimi-k31-pro", 3)
    expect(noPE["q-nope"].formula).toContain("Q^S")
    expect(noPE.kv.formula).not.toContain("RoPE")
    expect(graph("dsv32", 0).kv.formula).toContain("RoPE")
    const v4 = graph("dsv4", 6),
      v41 = graph("dsv41", 24)
    expect(v4["wo-a"].formula).toContain("RoPE")
    expect(v4.softmax.formula).toEqual(v41.softmax.formula)
    expect(v4.cache.formula).toContain("RoPE")
    expect(v41["wo-a"].formula).not.toContain("RoPE")
    expect(v41.inverse.formula).toContain("RoPE")
    expect(v41["index-score"].formula).toContain("\\bigcup")
  })
  it("uses per-block keys and tail lengths for QSA, per-position keys and the current block for MSA", () => {
    const qsa = graph("qwen4-moe", 3),
      msa = graph("minimax-m31-flash", 0)
    expect(qsa["index-key"].outputs.out).toMatch(/^B /)
    expect(qsa["index-score"].formula).toContain("\\sum")
    expect(qsa.visible.formula).toContain("\\bmod")
    expect(msa["index-key"].outputs.out).toMatch(/^N /)
    expect(msa["index-score"].formula).toContain("\\max")
    expect(msa.visible.formula).toContain("b_t")
  })
  it("recomputes both GLM loop scores with the second query", () => {
    const loop = graph("glm54", 26)
    expect(loop["pass-q"].formula).toContain("h_2")
    expect(loop.joint.formula).toContain("s_{2\\to1}")
    expect(loop["pass-values"].formula).toContain("\\sum")
    expect(graph("glm54", 25)["pass-q"]).toBeUndefined()
  })
})
