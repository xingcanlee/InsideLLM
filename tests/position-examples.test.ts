import { describe, expect, it } from "vitest"
import { models, entryById } from "../src/domain/catalog"
import { poolBudget } from "../src/domain/mechanisms/hunyuan"
import { defaultPosition, exampleExperts, slots, windowStart } from "../src/domain/model"
import { href, parseRoute } from "../src/domain/navigation"
import { memoryExamples, positionExamples } from "../src/domain/positionExamples"

describe("inspector token examples", () => {
  it("keeps shortcuts unique and reachable in the actual context, including DSpark", () => {
    for (const m of models) {
      for (const l of [...m.layers, ...m.draft]) {
        for (const step of ["attn", "ffn", "memory"] as const) {
          const positions = positionExamples(m, l, step, 1).map((e) => e.position)
          const expected =
            step === "attn"
              ? !["KDA", "GDN"].includes(l.attention)
              : step === "ffn"
                ? !!l.experts
                : !!(l.memory || l.ple)
          if (!expected) {
            expect(positions).toEqual([])
            continue
          }
          expect(positions[0]).toBe(0)
          expect(positions.at(-1)).toBe(defaultPosition)
          expect(positions.length).toBeLessThanOrEqual(6)
          expect(new Set(positions).size).toBe(positions.length)
          expect(positions.every((q) => Number.isInteger(q) && q >= 0 && q < m.context)).toBe(true)
        }
      }
    }
  })
  it("selects the first full slot, first eviction and first over-budget slot with zero-based indexing", () => {
    const { m } = entryById.get("dsv4")!
    const l = m.layers.find((l) => l.attention === "CSA")!
    const [, first, filled, slide, sparse] = positionExamples(m, l, "attn", 1)
    expect([first.path, filled.path, slide.path, sparse.path]).toEqual([1, 0, 0, 1])
    expect(filled.position + 1).toBe(m.window)
    expect(windowStart(filled.position, m.window)).toBe(0)
    expect(slots(first.position - 1, l.ratio)).toBe(0)
    expect(slots(first.position, l.ratio)).toBe(1)
    expect(windowStart(slide.position, m.window)).toBe(1)
    expect(slots(sparse.position - 1, l.ratio)).toBe(m.budget)
    expect(slots(sparse.position, l.ratio)).toBe(m.budget + 1)
    const hca = m.layers.find((l) => l.attention === "HCA")!
    const examples = positionExamples(m, hca, "attn", 1)
    expect(examples.some((e) => e.label.includes("Top-K"))).toBe(false)
    expect(examples.filter((e) => e.position === m.window - 1)).toEqual([
      expect.objectContaining({ path: 1, position: hca.ratio - 1 }),
    ])
  })
  it("uses the receiving layer's actual ratio for shared CSA2 slots, including uncompressed KV", () => {
    const { m } = entryById.get("dsv41")!
    for (const ratio of [1, 2]) {
      const l = m.layers.find((l) => l.ratio === ratio && l.kv !== l.index)!
      const scenes = positionExamples(m, l, "attn", 1)
      const top = scenes.find((s) => s.label === "超出 Top-K")!
      expect(scenes.some((s) => s.label === "首个压缩条目")).toBe(ratio > 1)
      expect(top.path).toBe(1)
      expect(slots(top.position - 1, ratio)).toBe(m.budget)
      expect(slots(top.position, ratio)).toBe(m.budget + 1)
    }
  })
  it("opens the second pass for window eviction and the first pass for sparse selection", () => {
    const { m } = entryById.get("glm54")!
    const [, filled, slide, top] = positionExamples(m, m.layers[m.loop!.start], "attn", 1)
    expect([filled.path, slide.path, top.path]).toEqual([1, 1, 0])
    expect([filled.position, slide.position, top.position]).toEqual([
      m.loop!.window - 1,
      m.loop!.window,
      m.budget,
    ])
    const outside = positionExamples(m, m.layers[m.loop!.start - 1], "attn", 1)
    expect(outside[1]).toMatchObject({ position: m.budget, path: 1 })
  })
  it("applies the QSA budget to full blocks and the MSA budget to past blocks", () => {
    for (const id of ["qwen4-moe", "minimax-m31-flash"]) {
      const { m } = entryById.get(id)!
      const l = m.layers.find((l) => l.attention === "QSA" || l.attention === "MSA")!
      const [, filled, second, over] = positionExamples(m, l, "attn", 1)
      const size = m.blockSize!
      expect([filled.position, second.position]).toEqual([size - 1, size])
      const qsa = l.attention === "QSA"
      const budget = qsa ? m.budget / size : m.budget
      const count = (q: number) => Math.floor((q + (qsa ? 1 : 0)) / size)
      expect(over.path).toBe(1)
      expect(count(over.position - 1)).toBe(budget)
      expect(count(over.position)).toBe(budget + 1)
    }
  })
  it("distinguishes adjacent deterministic MoE examples from the default selection", () => {
    for (const m of models) {
      for (const l of [...m.layers, ...m.draft]) {
        if (!l.experts) continue
        const positions = positionExamples(m, l, "ffn", 1).map((e) => e.position)
        expect(positions).toEqual([0, 1, defaultPosition])
        const selections = positions.map((q) => exampleExperts(l, q).join(","))
        expect(new Set(selections).size).toBe(3)
      }
    }
  })
  it("keeps legacy positions outside the presets linkable and restores the default context", () => {
    const { m } = entryById.get("dsv41")!
    const base = "#/dsv41/layer/16/attn"
    const link = base + "?token=4095"
    const route = parseRoute(models, link)
    const scenes = positionExamples(m, m.layers[route.layer], route.step, route.gram)
    expect(scenes.some((s) => s.position === route.token)).toBe(false)
    expect(href(route)).toBe(link)
    expect(scenes.at(-1)!.position).toBe(4094)
    expect(href({ ...route, token: scenes.at(-1)!.position })).toBe(base)
  })
  it("counts whole IndexPool groups rather than individual positions", () => {
    const { m } = entryById.get("hy41-flash")!
    const pool = m.hy4!.flash!.pool
    const [, first, sparse] = positionExamples(m, m.layers[0], "attn", 1)
    expect(poolBudget(pool, first.position).history).toBe(1)
    expect(poolBudget(pool, sparse.position - 1).visible).toBe(sparse.position)
    expect(poolBudget(pool, sparse.position).visible).toBe(sparse.position + 1 - pool.size)
  })
  it("matches the selected n-gram order and each model's memory mask", () => {
    const { m } = entryById.get("dsv41")!
    const l = m.layers.find((l) => l.memory)!
    for (const gram of [0, 1, 2]) {
      expect(positionExamples(m, l, "memory", gram)[1].position).toBe(gram + 1)
    }
    const qwen = entryById.get("qwen4-moe")!.m
    const ple = qwen.layers.find((l) => l.ple)!
    const [, gram, taps] = positionExamples(qwen, ple, "memory", 1)
    expect(gram.position + 1).toBe(qwen.gated!.max)
    expect(taps.position).toBe((qwen.gated!.kernel - 1) * qwen.gated!.max)
    expect(memoryExamples(m)[1]).toBe("图像 Token")
    expect(memoryExamples(entryById.get("hy41-flash")!.m)[1]).toBe("无有效哈希")
  })
})
