import { describe, it, expect } from "vitest"
import { entries, models } from "../src/domain/catalog"
import { compareColumns, specifications, layerFacts } from "../src/domain/comparison"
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
  it("keeps unknown formats distinct and ignores release identifiers", () => {
    const rows = compare("glm52", "glm53")
    expect(rows.find((r) => r.name === "量化格式")?.cells.map((c) => c.text)).toEqual(["未声明", "FP8"])
    expect(rows.find((r) => r.name === "物理层数")?.different).toBe(false)
    expect(compare("qwen35-27b", "qwen36-27b", "qwen38-27b").filter((r) => r.different)).toHaveLength(0)
  })
  it("counts changed fields against the selected baseline and includes execution changes", () => {
    const rows = compare("glm51", "glm52", "glm53", "glm54")
    expect(rows.find((r) => r.name === "主干执行次数")?.changes).toEqual([false, false, false, true])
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
