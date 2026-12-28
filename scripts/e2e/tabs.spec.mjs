import { test, expect } from "./fixtures.mjs"
import assert from "node:assert/strict"
import { explorer } from "./explorer.mjs"

for (const route of [
  "dsv41/layer/14/attn",
  "dsv41/layer/0/ffn",
  "qwen4-moe/layer/34/ffn",
  "glm53/layer/0/ffn",
  "minimax-m31-flash/layer/3/ffn",
]) {
  test(`${route} 全景文字与详情标签栏稳定性`, async ({ page, settle }) => {
    const { el, width } = explorer(page)
    async function checkTabs() {
      await settle()
      const nav = el(".inspector nav")
      await nav.evaluate((node) => {
        const scroller = node.closest(".moduleBody")
        const y = node.getBoundingClientRect().top
        if (getComputedStyle(scroller).overflowY === "visible") window.scrollBy(0, y - 80)
        else scroller.scrollTop += y - scroller.getBoundingClientRect().top - 12
      })
      const start = await nav.boundingBox()
      for (const i of [1, 2, 0]) {
        const tab = nav.locator("button").nth(i)
        await tab.click()
        await settle()
        await expect(tab).toHaveAttribute("aria-pressed", "true")
        const end = await nav.boundingBox()
        for (const key of ["x", "y", "width"])
          assert.ok(
            Math.abs(start[key] - end[key]) < 1,
            page.url() + " unstable tabs " + key + " " + start[key] + " to " + end[key],
          )
      }
    }
    const id = route.split("/")[0]
    await page.goto("#/" + id)
    await expect(el("[data-layer=L0]")).toBeVisible()
    for (const w of [768, 390, 1280]) {
      await width(w)
      const fits = await el("svg.paper").evaluate(async (svg) => {
        for (let i = 0; i < 5; i++) {
          await new Promise((resolve) => requestAnimationFrame(resolve))
          const viewport = svg.getBoundingClientRect()
          for (const tile of svg.querySelectorAll("[data-layer] .target")) {
            const glyph = tile.querySelector('g[aria-hidden="true"]').getBoundingClientRect()
            const box = tile.getBoundingClientRect()
            for (const text of tile.querySelectorAll("text")) {
              const rect = text.getBoundingClientRect()
              if (
                rect.left < box.left ||
                rect.right > box.right ||
                (rect.right > glyph.left && rect.top < glyph.bottom && rect.bottom > glyph.top)
              )
                return tile.outerHTML.slice(0, 150)
            }
          }
          for (const node of svg.querySelectorAll("[data-layer],.target,[data-flow],.caption,.mid")) {
            const rect = node.getBoundingClientRect()
            if (rect.left < viewport.left - 1 || rect.right > viewport.right + 1)
              return node.outerHTML.slice(0, 100)
          }
        }
        return true
      })
      assert.equal(fits, true, id + " at " + w + "px: " + fits)
    }
    await page.goto("#/" + route)
    await expect(el(".moduleBody")).toBeVisible()
    await checkTabs()
    await page.getByRole("button", { name: "展开详情", exact: true }).click()
    await checkTabs()
    await page.getByRole("button", { name: "恢复分栏", exact: true }).click()
    await width(768)
    await checkTabs()
    await width(390)
    await checkTabs()
    await width(1280)
  })
}
