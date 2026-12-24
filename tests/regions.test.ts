import { describe, it, expect } from "vitest"
import { models } from "../src/domain/catalog"
import { executionSlots, regionLayout, regions, residualSources } from "../src/domain/regions"
import { parseRoute, href } from "../src/domain/navigation"
import { range } from "../src/domain/model"

const model = (id: string) => models.find((m) => m.id === id)!
const glm = model("glm54")
describe("expandable regions", () => {
  it("keeps layer identities stable across two passes and shifts the coda", () => {
    expect(regions(glm).map((r) => r.end - r.start)).toEqual([26, 28, 24])
    const slots = glm.layers.map((l) => executionSlots(glm, l))
    expect([25, 26, 27, 53, 54, 77].map((i) => slots[i])).toEqual([
      [25],
      [26, 54],
      [27, 55],
      [53, 81],
      [82],
      [105],
    ])
    expect(slots.flat().sort((a, b) => a - b)).toEqual(range(106))
  })
  it.each(["kimi-k3", "kimi-k31-pro"])("reads the completed prefix only once at the %s boundary", (id) => {
    const m = model(id)
    expect(regions(m).map((r) => r.end - r.start)).toEqual([12, 12, 12, 12, 12, 12, 12, 9])
    expect(residualSources(m, m.layers[0], false)).toEqual(["Embedding"])
    expect(residualSources(m, m.layers[12], false)).toEqual(["Embedding", "B0 完整前缀"])
    expect(residualSources(m, m.layers[12], true)).toEqual(["Embedding", "B0", "B1 当前前缀"])
    expect(residualSources(m, m.layers[27], false)).toEqual(["Embedding", "B0", "B1", "B2 当前前缀"])
  })
  it.each([320, 390, 768, 1024, 1440])("lays out every layer exactly once at width %i", (width) => {
    for (const m of models) {
      if (!m.loop && !m.kimi) {
        expect(regionLayout(m, width, null)).toBeUndefined()
        continue
      }
      expect(regionLayout(m, width, "closed")?.tiles).toEqual([])
      expect(regionLayout(m, width, "all")).toBeUndefined()
      const indices = regions(m).flatMap(({ start, end }) => {
        const g = regionLayout(m, width, start)!
        expect(g.tiles).toHaveLength(end - start)
        return g.tiles.map(({ l, x, y, w, h }) => {
          expect(x - w / 2 >= 0 && x + w / 2 <= g.width && y - h / 2 > g.top && y + h / 2 < g.detail).toBe(
            true,
          )
          return l.index
        })
      })
      expect(indices).toEqual(range(m.layers.length))
    }
  })
  it("restores canvas state only on supported panoramas", () => {
    for (const focus of ["closed", "all", "0", "27", "77"]) {
      const hash = "#/glm54?focus=" + focus
      expect(href(parseRoute(models, hash))).toBe(hash)
    }
    for (const hash of [
      "#/glm54?focus=78",
      "#/glm54?focus=-1",
      "#/glm54/layer/1?focus=27",
      "#/dsv41?focus=all",
    ]) {
      expect(parseRoute(models, hash).focus).toBeNull()
    }
  })
})
