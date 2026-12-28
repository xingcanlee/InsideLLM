import { test, expect } from "./fixtures.mjs"
import assert from "node:assert/strict"

// Keyboard and narrow-screen checks for module, comparison and diagram drill-downs.
for (const width of [320, 844]) {
  test(`${width}px 模块、推演和对比的键盘焦点`, async ({ page, settle }) => {
    const button = (name) => page.getByRole("button", { name, exact: true })
    await page.setViewportSize({ width, height: 800 })
    await page.goto("#/dsv4/layer/3")
    const attention = page.locator('.layerWorkspace [data-step="attn"]').first()
    await expect(attention).toBeVisible()
    await settle()
    await attention.press("Enter")
    await expect(page).toHaveURL(/#\/dsv4\/layer\/3\/attn$/)
    const graph = page.locator(".detail .openGraph")
    await expect(graph).toBeVisible()
    await settle()
    assert.ok((await graph.boundingBox()).height < 40, "module actions must stay on one line")
    await page.locator(".detail").getByRole("button", { name: "原理推演" }).click()
    await expect(button("HCA")).toBeVisible()
    if (width === 320) {
      const scale = () =>
        page
          .locator('[data-inspect-id="csa-comp-cache"]')
          .first()
          .evaluate((node) => node.getScreenCTM().a)
      const rail = page.getByRole("group", { name: "逐步搭建步骤" }).locator("button")
      await rail.first().click()
      await settle()
      const focused = await scale()
      await rail.last().click()
      await settle()
      assert.ok(
        focused > (await scale()) * 1.4,
        "small screens follow the active step and restore the full graph",
      )
    }
    const cache = page.locator('[data-inspect-id="csa-comp-cache"]')
    await expect(cache).toBeVisible()
    await settle()
    const scale = () => cache.evaluate((node) => node.getScreenCTM().a)
    const before = await scale()
    await cache.press("Enter")
    await button("聚焦固定图元").click()
    await settle()
    const after = await scale()
    assert.ok(after > before)
    await cache.focus()
    await page.keyboard.press("Tab")
    await expect(page.locator('[data-inspect-id="hca-completed"]')).toBeFocused()
    await page.keyboard.press("Escape")
    await expect(button("聚焦固定图元")).not.toBeAttached()
    await button("适应画布").click()
    await button("Prefill").click()
    const latent = page.locator('[data-inspect-id="q-latent"]')
    await latent.press("Enter")
    await expect(button("聚焦固定图元")).toBeVisible()
    await expect(latent).toContainText(/N/)
    await page.goto("#/compare?models=dsv4,glm54,dsv41,hy41-flash&view=layers&layers=3,0,14,0")
    await button("查看算子").click()
    for (let i = 0; i < 12; i++) {
      await page.keyboard.press("Tab")
      await settle()
      const visible = await page.evaluate(() => {
        const el = document.activeElement
        const rect = el.getBoundingClientRect()
        return (
          !!el.closest("[data-operator-group]") &&
          el.contains(document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2))
        )
      })
      assert.ok(visible, `${width}px comparison keyboard target ${i} hidden`)
    }
  })
}
