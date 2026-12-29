import { describe, it, expect } from "vitest"
import { entries, models } from "../src/domain/catalog"
import { compareColumns, specifications, layerFacts } from "../src/domain/comparison"
import { comparisonTargets } from "../src/domain/compareLayers"
import { operatorColumn } from "../src/domain/operatorColumn"
import { parseRoute, href } from "../src/domain/navigation"

const get = (id: string) => entries.find((e) => e.m.id === id)!
const compare = (...ids: string[]) =>
  compareColumns(ids.map((id) => specifications(get(id)))).flatMap((g) => g.rows)

describe("comparison routes", () => {
  it("keeps order, independent layer selections and filters in share links", () => {
    const link = "#/compare?models=glm54,kimi-k31-pro&view=layers&diff=1&layers=26,3&step=ffn"
    const route = parseRoute(models, link)
    expect(href(route)).toEqual(link)
    expect(route.model).toBe("glm54")
    expect(route.comparison?.items).toEqual([
      { id: "glm54", layer: 26 },
      { id: "kimi-k31-pro", layer: 3 },
    ])
  })
  it("opens on the GLM loop while respecting explicit zero layers and modules", () => {
    const base = "#/compare?models=glm51,glm52,glm53,glm54&view=layers"
    expect(href(parseRoute(models, base))).toBe(base + "&layers=26,26,26,26")
    const zeros = base + "&layers=0,0,0,0"
    expect(href(parseRoute(models, zeros))).toBe(zeros)
    expect(href(parseRoute(models, base + "&step=ffn"))).toBe(zeros + "&step=ffn")
    expect(href(parseRoute(models, "#/compare?models=glm51,glm52&view=layers"))).toContain("layers=3,3")
  })
  it("only offers memory for models with reachable memory layers, even when none is selected yet", () => {
    const query = (ids: string) => "#/compare?models=" + ids + "&view=layers&layers=0,0&step=memory"
    expect(href(parseRoute(models, query("dsv4,glm54")))).toBe(
      "#/compare?models=dsv4,glm54&view=layers&layers=0,0",
    )
    for (const id of ["dsv41", "qwen4-moe", "hy41-flash"]) {
      const link = query("dsv4," + id)
      expect(href(parseRoute(models, link))).toBe(link)
    }
    expect(href(parseRoute(models, "#/compare?step=ffn"))).toBe("#/compare")
  })
  it("discards bad IDs and duplicates without shifting layers and caps at four", () => {
    const route = parseRoute(
      models,
      "#/compare?models=invalid,glm54,glm54,dsv41,glm53,glm52,glm51&view=layers&layers=1,78,2,14,-1,3,4&step=constructor",
    )
    expect(href(route)).toBe("#/compare?models=glm54,dsv41,glm53,glm52&view=layers&layers=0,14,0,3")
    expect(href(parseRoute(models, "#/compare?models=x&view=layers&diff=1"))).toBe("#/compare")
  })
})

describe("architecture comparison", () => {
  it("offers real transitions without reporting identical models as different", () => {
    const picks = (...ids: string[]) => comparisonTargets(ids.map((id) => get(id).m))
    expect(picks("glm51", "glm54")).toMatchObject([
      { layer: 26, step: "attn", different: true },
      { layer: 3, step: "attn", different: true },
      { layer: 3, step: "ffn", different: false },
      { layer: 0, step: "attn", different: false },
    ])
    expect(picks("qwen35-27b", "qwen36-27b", "qwen38-27b")).toMatchObject([
      { layer: 3, step: "attn", different: false },
      { layer: 0, step: "attn", different: false },
    ])
    expect(picks("dsv4", "dsv41")).toContainEqual(
      expect.objectContaining({ layer: 1, step: "memory", different: true }),
    )
  })
  it("only synchronizes equivalent physical indices, with no duplicate targets", () => {
    for (const [i, a] of models.entries())
      for (const b of models.slice(i + 1)) {
        const targets = comparisonTargets([a, b])
        expect(targets.every((t) => a.layers[t.layer] && b.layers[t.layer])).toBe(true)
        expect(new Set(targets.map((t) => t.step + t.layer)).size).toBe(targets.length)
        for (const t of targets.filter((t) => t.different)) {
          const rows = compareColumns([a, b].map((m) => layerFacts(get(m.id), m.layers[t.layer]))).flatMap(
            (g) => g.rows,
          )
          expect(rows.some((r) => r.different)).toBe(true)
        }
      }
  })
  it("keeps unknown formats distinct and ignores release identifiers", () => {
    const rows = compare("glm52", "glm53")
    expect(rows.find((r) => r.name === "量化格式")?.cells.map((c) => c.text)).toEqual(["未声明", "FP8"])
    expect(rows.find((r) => r.name === "物理层数")?.different).toBe(false)
    expect(compare("qwen35-27b", "qwen36-27b", "qwen38-27b").filter((r) => r.different)).toHaveLength(0)
  })
  it("counts changed fields against the selected baseline and includes execution changes", () => {
    const rows = compare("glm51", "glm52", "glm53", "glm54")
    expect(rows.find((r) => r.name === "前向执行层数")?.changes).toEqual([false, false, false, true])
    expect(rows.find((r) => r.name === "上下文上限")?.changes).toEqual([false, true, true, true])
    expect(rows.find((r) => r.name === "复用索引的层数")?.cells.at(-1)?.text).toBe("57")
    const glm = get("glm54")
    expect(layerFacts(glm, glm.m.layers[26]).物理层结构.执行位置.text).toBe("26、54")
  })
  it("generates valid module links and never leaks non-finite values", () => {
    for (const e of entries) {
      for (const cell of Object.values(specifications(e)).flatMap((g) => Object.values(g))) {
        expect(cell.text).not.toMatch(/NaN|undefined|Infinity/)
        if (cell.href) expect(href(parseRoute(models, cell.href))).toBe(cell.href)
      }
    }
  })
  it("uses layer-specific heads, budgets and pinned cross-layer references", () => {
    const facts = (id: string, index: number) => {
      const e = get(id)
      return layerFacts(e, e.m.layers[index]).物理层结构
    }
    expect(facts("qwen35-27b", 0).头数.text).toBe("16 Q/K · 48 V")
    expect(specifications(get("dsv41")).基础规格["CED 分段"].href).toBe("#/dsv41/layer/20/attn")
    expect(facts("dsv41", 19)["CED 分段"].text).toBe("因果编码器")
    expect(facts("dsv41", 20)["CED 分段"].text).toBe("解码器")
    expect(facts("dsv41", 26).候选池来源.href).toBe("#/dsv41/layer/20/attn")
    expect(facts("dsv41", 26).索引来源.href).toBe("#/dsv41/layer/24/attn")
    expect(facts("glm54", 26).循环局部窗口.text).toBe("128")
    expect(facts("dsv4", 0)["Top-K 上限"].text).toBe("—")
    expect(facts("minimax-m31-flash", 0)["Top-K 上限"].text).toBe("16 块 × 128")
    for (const e of entries)
      for (const layer of e.m.layers) {
        const row = facts(e.m.id, layer.index)
        for (const cell of Object.values(row)) {
          if (cell.href) expect(href(parseRoute(models, cell.href))).toBe(cell.href)
        }
      }
  })
  it("matches the tensor panel's expert group output axes", () => {
    const rows = Object.values(operatorColumn(get("dsv4"), 6, "ffn"))[0]
    expect(rows.down.shape).toBe("6 \\times 4096")
    expect(rows.gate.note).toContain("单专家")
  })
  it("aligns dependency nodes by id, including missing modules and cross-layer sources", () => {
    const a = get("dsv41")
    const b = get("glm54")
    const rows = compareColumns([operatorColumn(a, 14, "memory"), operatorColumn(b, 26, "memory")]).flatMap(
      (g) => g.rows,
    )
    expect(rows.length).toBeGreaterThan(0)
    expect(rows.every((r) => r.different)).toBe(true)
    const attn = compareColumns([operatorColumn(a, 26, "attn"), operatorColumn(a, 26, "attn")]).flatMap(
      (g) => g.rows,
    )
    expect(attn.every((r) => !r.different)).toBe(true)
    expect(attn.some((r) => r.cells[0].note?.includes("来自 L24"))).toBe(true)
  })
})
