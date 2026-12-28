import { describe, expect, it } from "vitest"
import temml from "temml"
import { models } from "../src/domain/catalog"
import { experiment } from "../src/domain/attention-lab/experiment"
import {
  SCENES,
  buildLesson,
  defaultLabState,
  defaultModelForScene,
  sceneForLayer,
} from "../src/domain/attention-lab/scenes"
import { href, parseRoute } from "../src/domain/navigation"

describe("interactive attention examples", () => {
  it("runs every scene at causal boundaries with normalized probabilities and renderable derivations", () => {
    for (const { id } of SCENES) {
      const { m, l } = defaultModelForScene(models, id)
      const lesson = buildLesson(m, l, id)
      for (const query of [0, 4, 5]) {
        const state = { ...defaultLabState(id, m, l, true), query, decode: query === 4 }
        const { rows } = experiment(state, lesson)
        for (const { cells, probabilities, name } of rows) {
          expect(cells.length).toBeGreaterThan(0)
          if (probabilities) expect(cells.reduce((s, c) => s + c.v, 0)).toBeCloseTo(1, 10)
          for (const c of cells) {
            expect(Number.isFinite(c.v) || c.masked, id + " " + c.id).toBeTruthy()
            if (id === "swa" && name === "示例打分") expect(c.tex).toBeUndefined()
            else expect(temml.renderToString(c.tex!, { throwOnError: true })).toContain("<math")
          }
        }
      }
    }
  })
  it("keeps RoPE positions selectable and drops the redundant probability switch from old MLA links", () => {
    const rope = parseRoute(models, "#/lab/rope?experiment=1&kp=15")
    expect(rope.lab?.keyPos).toBe(5)
    const legacy = parseRoute(models, "#/lab/mla?experiment=1&absorb=0&cr=1")
    expect(legacy.lab?.coupledRope).toBe(true)
    expect(href(legacy)).not.toContain("absorb=")
  })
  it("uses the bound mechanism variant and preserves teaching settings when sharing links", () => {
    const seen = new Set<string>()
    for (const m of models)
      for (const l of m.layers) {
        if (seen.has(l.attention)) continue
        seen.add(l.attention)
        const scene = sceneForLayer(l)
        const lesson = buildLesson(m, l, scene)
        const route = parseRoute(models, `#/lab/${m.id}/layer/${l.index}?experiment=1&q=0&share=1`)
        expect(route.lab?.experiment).toBe(true)
        expect(route.lab?.sharedKV).toBe(scene === "heads")
        expect(parseRoute(models, href(route))).toEqual(route)
        const data = experiment(route.lab!, lesson)
        if (scene === "blocks") expect(data.note).toContain(l.attention)
        if (scene === "compression")
          expect(data.rows.some((row) => row.name === "索引分数")).toBe(l.attention === "CSA")
      }
    expect(parseRoute(models, "#/lab/dense?experiment=1&op=softmax").lab?.experiment).toBe(false)
  })
})
