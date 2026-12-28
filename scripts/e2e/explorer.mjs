import { expect } from "./fixtures.mjs"
import assert from "node:assert/strict"

export function explorer(page) {
  const el = (selector) => page.locator(selector)
  const click = (selector) => el(selector).click()
  const step = (id) => click(`[data-step="${id}"] .hotspot`)
  const layer = (i) => click(`[aria-label="L${i}"]`)
  const fullMap = async () => {
    const all = page.getByRole("button", { name: "全部层", exact: true })
    if (await all.count()) await all.click()
    await expect(el("[data-layer=L0]")).toBeVisible()
  }
  const model = async (id) => {
    await click(".modelName")
    await click(`[data-choice="${id}"]`)
    await expect(page).toHaveURL((url) => url.hash.split("?")[0] === "#/" + id)
  }
  // Some selectors describe a list (e.g. layer choices). Match at least one item.
  const verify = (selector, pattern) => expect(el(selector)).toContainText([pattern])
  const width = async (w) => {
    await page.setViewportSize({ width: w, height: 830 })
    await page.evaluate(() => document.fonts.ready)
    const overflow = await page.evaluate(() =>
      [
        ...document.querySelectorAll(
          "body,.picture,.context,.blockHead,.bar,.node,.phase,.draftChain,.spec dl",
        ),
      ]
        .filter((el) => el.scrollWidth > el.clientWidth + 2)
        .map((el) => el.className || "body"),
    )
    assert.deepEqual(overflow, [], "overflow at " + w + " " + page.url())
    if (await el(".detail").count()) {
      assert.equal(await el(".board").isVisible(), w >= 701)
      assert.equal(
        await el(".inspector").evaluate((node) => node.scrollHeight <= node.clientHeight + 2),
        true,
        "details clipped at " + w + " " + page.url(),
      )
    }
  }
  const checkFeedback = async (selector) => {
    const a = await el(".toast").boundingBox(),
      b = await el(selector).boundingBox()
    assert.ok(
      a &&
        b &&
        (a.y + a.height <= b.y || a.x + a.width <= b.x || b.x + b.width <= a.x || b.y + b.height <= a.y),
    )
  }
  const zoomValue = () => el(".zoomBar span").innerText()
  return { el, click, layer, step, model, fullMap, verify, width, checkFeedback, zoomValue }
}
