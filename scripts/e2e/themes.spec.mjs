import { test, expect } from "./fixtures.mjs"
import assert from "node:assert/strict"

for (const colorScheme of ["dark", "light"]) {
  for (const width of [390, 1280]) {
    test(`${colorScheme} ${width}px 关键页面无横向溢出`, async ({ page, settle }) => {
      const go = async (hash) => page.goto("#/" + hash)
      await page.emulateMedia({ colorScheme })
      await page.setViewportSize({ width, height: 844 })
      for (const [hash, selector] of [
        ["", ".homePage"],
        ["dsv41", ".board [data-layer=L14]"],
        ["dsv41/layer/14", ".layerWorkspace [data-step=memory]"],
        ["dsv41/layer/14/attn?tab=1", "[data-tensor=topk]"],
        ["lab/dsv41/layer/14", "[data-attention-lab] .paper"],
        ["compare", ".matrixTable"],
      ]) {
        await go(hash)
        await expect(page.locator(selector).first()).toBeAttached()
        await settle()
        const overflow = await page.evaluate(() =>
          [
            ...document.querySelectorAll(
              "body,.bar,.moduleBody,.reading,.inspector,.picture,.comparison,.crumbs,[data-attention-lab]",
            ),
          ]
            .filter((n) => n.scrollWidth > n.clientWidth + 2)
            .map((n) => n.className || n.tagName),
        )
        assert.deepEqual(overflow, [], width + " " + colorScheme + " " + hash)
      }
    })
  }
}
