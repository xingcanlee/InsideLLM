import { test, expect } from "./fixtures.mjs"
import assert from "node:assert/strict"
import { explorer } from "./explorer.mjs"

for (const scene of [
  "dense",
  "rope",
  "heads",
  "mla",
  "delta",
  "dsa",
  "blocks",
  "compression",
  "swa",
  "csa2",
]) {
  test(`${scene} 公式、布局和张量维度切换`, async ({ page, settle }) => {
    const { el } = explorer(page)
    await page.setViewportSize({ width: 1280, height: 860 })
    await page.goto("#/lab/" + scene)
    await expect(el("[data-attention-lab]")).toBeVisible()
    await settle()
    const stats = await page.evaluate(() => ({
      selects: document.querySelectorAll("select").length,
      math: document.querySelectorAll("math").length,
      hasHeader: !!document.querySelector("header .logo"),
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    }))
    await expect(el("[data-attention-lab] .boardBar")).not.toContainText(/批量 B|上下文 N|色块示意/, {
      useInnerText: true,
    })
    if (scene === "delta") {
      const offsets = await el('[data-inspect-id="delta-rule"] math').evaluate((math) => {
        const original = math.style.fontFamily
        const measure = (font) => {
          math.style.fontFamily = font
          return [...math.querySelectorAll('mi[mathvariant="normal"]')]
            .filter((id) => id.textContent === "T")
            .map((id) => id.getBoundingClientRect().top)
        }
        return [measure("serif"), measure(original)]
      })
      for (const tops of offsets) {
        assert.equal(tops.length, 2)
        assert.ok(Math.abs(tops[0] - tops[1]) < 1, "nested transposes must align: " + tops.join(", "))
      }
    }
    const mode = page.getByRole("group", { name: "张量维度" })

    const math = el("[data-attention-lab] .paper math")
    const symbolic = math.filter({ hasText: /^B×/ })
    await mode.getByRole("button", { name: "符号" }).click()
    await expect(symbolic.first()).toBeAttached()
    await mode.getByRole("button", { name: "数值" }).click()
    await expect(math.filter({ hasText: /^1×/ }).first()).toBeAttached()
    await expect(symbolic).toHaveCount(0)
    await mode.getByRole("button", { name: "符号" }).click()
    await expect(symbolic.first()).toBeAttached()
    assert.equal(stats.selects, 0, "native <select> found in " + scene)
    assert.ok(stats.math > 0, "missing Temml <math> in " + scene)
    assert.equal(stats.hasHeader, true, "missing global Switcher in " + scene)
    assert.ok(stats.overflow <= 2, "horizontal overflow in " + scene + ": " + stats.overflow)
  })
}

test("Dense 分式、显存自定义长度和 Decode 缓存联动", { tag: "@smoke" }, async ({ page }) => {
  const { el, verify } = explorer(page)
  await page.setViewportSize({ width: 1280, height: 860 })
  await page.goto("#/lab/dense")
  await expect(el("[data-attention-lab] .paper")).toBeVisible()
  await expect(el("[data-attention-lab] .paper")).not.toContainText(/架构基线|Prefill 并行阶段/)
  await page.getByRole("button", { name: "上一步", exact: true }).click()
  await page.getByRole("button", { name: "推演详情" }).click()
  await verify('dialog[open] [aria-current="step"]', "Softmax")
  await expect(el('dialog[open] [aria-current="step"] math').first()).toBeVisible()
  // The diagram and the current derivation use different base sizes, but the
  // fraction must not shrink the radical or reduce its index a second time.
  const scoreMath = await el(
    'svg.paper math:has(mfrac), dialog[open] [aria-current="step"] math:has(mfrac)',
  ).evaluateAll((nodes) =>
    nodes.map((math) => {
      const size = (node) => parseFloat(getComputedStyle(node).fontSize)
      const box = math.closest("foreignObject, .scroll-surface").getBoundingClientRect()
      const rect = math.getBoundingClientRect()
      return {
        font: getComputedStyle(math).fontFamily,
        base: size(math),
        variable: size(math.querySelector("msqrt mi")),
        index: size(math.querySelector("msqrt msub > :last-child")),
        fits: rect.top >= box.top - 1 && rect.bottom <= box.bottom + 1,
      }
    }),
  )
  assert.equal(scoreMath.length, 2)
  assert.equal(scoreMath[0].font, scoreMath[1].font)
  for (const { base, variable, index, fits } of scoreMath) {
    assert.equal(variable, base)
    assert.ok(index > 0.6 * base && index < base, "unexpected radical subscript size")
    assert.ok(fits, "attention score fraction clipped")
  }
  await page.getByRole("tab", { name: "显存估算" }).click()
  await verify("dialog[open]", "示例单层")
  const customLength = page.getByLabel("自定义上下文长度")
  await expect(customLength).not.toBeVisible()
  await verify('dialog[open] [aria-label="上下文长度预设"]', "1")
  await page.getByText("自定义", { exact: true }).click()
  await customLength.fill("4095")
  await customLength.press("Enter")
  await verify("dialog[open]", "4,095")
  await expect(el("dialog[open] summary:focus")).toBeVisible()
  await page.keyboard.press("Space")
  await expect(customLength).not.toBeVisible()
  await page.keyboard.press("Escape")
  await page.getByRole("button", { name: "Decode", exact: true }).click()
  await page.getByRole("group", { name: "张量维度" }).getByRole("button", { name: "数值" }).click()
  await verify('[data-inspect-id="mha-k"]', "1×32×1×128")
  await verify('[data-inspect-id="mha-kcache"]', "1×32×4095×128")
  await el('[data-inspect-id="mha-kcache"]').press("Enter")
  await expect(el('[aria-label="聚焦固定图元"]')).toBeVisible()
  await page.getByRole("button", { name: "符号", exact: true }).click()
  await expect(el('[aria-label="聚焦固定图元"]')).toBeVisible()
  await page.keyboard.press("Escape")
  await page.getByRole("button", { name: "推演详情" }).click()
  await el("dialog[open] summary").filter({ hasText: "张量维度对照" }).click()
  await verify("#lab-panel-formula dl", "N=4095")
  await page.keyboard.press("Escape")
})

test("从 L24 进入推演并返回", async ({ page }) => {
  const { el } = explorer(page)
  await page.goto("#/dsv41/layer/24/attn")
  await expect(el(".modulePanel")).toBeVisible()
  await page.getByRole("button", { name: "原理推演" }).first().click()
  await expect(page).toHaveURL(/#\/lab\/dsv41\/layer\/24/)
  await expect(el("[data-attention-lab]")).toBeVisible()
  await expect(el("select")).toHaveCount(0)
  await page.getByRole("button", { name: "返回" }).click()
  await expect(page).toHaveURL(/#\/dsv41\/layer\/24\/attn/)
})
