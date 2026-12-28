import { test, expect } from "./fixtures.mjs"
import assert from "node:assert/strict"
import { explorer } from "./explorer.mjs"

test("复制反馈和画布缩放上下限", async ({ page }) => {
  const { el, verify, checkFeedback } = explorer(page)
  await page.goto("#/dsv41")
  await page.evaluate(() =>
    Object.defineProperty(navigator, "clipboard", { value: { writeText: async () => {} } }),
  )
  await page.getByRole("button", { name: "复制链接", exact: true }).click()
  await verify(".toast", "链接已复制")
  await checkFeedback(".pickLayer")
  const zoom = el(".zoomBar span")
  const before = await zoom.innerText()
  await page.getByRole("button", { name: "放大画布" }).click()
  await expect(zoom).not.toHaveText(before)
  await page.getByRole("button", { name: "适应画布" }).click()
  await expect(zoom).toHaveText(before)
  for (const [name, count, limit] of [
    ["缩小画布", 16, "8%"],
    ["放大画布", 23, "500%"],
  ]) {
    const target = page.getByRole("button", { name })
    await target.evaluate((b, n) => {
      for (let i = 0; i < n; i++) b.click()
    }, count)
    await expect(zoom).toHaveText(limit)
    await expect(target).toBeDisabled()
  }
  await page.getByRole("button", { name: "适应画布" }).click()
})

test("选层、复用高亮、固定预览与 DSpark 边界", { tag: "@smoke" }, async ({ page }) => {
  const { el, click, layer, verify } = explorer(page)
  await page.goto("#/dsv41")
  await click(".pickLayer")
  await expect(el(".pickList [aria-pressed=true]")).toHaveCount(0)
  const groupTitles = () => el(".pickList h2").allInnerTexts()
  assert.deepEqual(await groupTitles(), ["主干层 40", "DSpark 草稿阶段 3"])
  assert.equal((await el(".pickerDialog").innerText()).match(/主干层/g)?.length, 1)
  assert.equal((await el(".pickerDialog").innerText()).match(/DSpark 草稿阶段/g)?.length, 1)
  const beforeSearch = await el(".pickerDialog").boundingBox()
  await el(".pickerDialog input").fill("not-a-layer")
  await verify(".pickerDialog", "未找到对应层")
  assert.deepEqual(await groupTitles(), [])
  const emptySearch = await el(".pickerDialog").boundingBox()
  assert.deepEqual(emptySearch, beforeSearch)
  await page.keyboard.press("Escape")
  await expect(el(".pickerDialog")).toBeHidden()
  await click(".pickLayer")
  await expect(el(".pickerDialog input")).toHaveValue("")
  await el(".filterList").getByText("复用 KV", { exact: true }).click()
  await expect(el(".pickList button[aria-pressed]")).toHaveCount(34)
  assert.deepEqual(await groupTitles(), ["主干层 34"])
  await verify(".pickList button[aria-pressed]", "重算 Top-K")
  await el(".filterList").getByText("全复用", { exact: true }).click()
  await expect(el(".pickList button[aria-pressed]")).toHaveCount(30)
  await el(".filterList").getByText("计算 KV", { exact: true }).click()
  await el(".pickerDialog").getByText("全景高亮").click()
  await expect(el("[data-highlight=yes]")).toHaveCount(4)
  await page.mouse.move(0, 0)
  await el('[aria-label="L14"]').focus()
  await verify('[data-preview="L14"]', "按 2:1 压缩长程 KV")
  await el(".legend").getByText(/清除/).click()
  await el('[data-layer="L26"] .target').focus()
  await verify('[data-preview="L26"]', "复用 L24 的 Top-K")
  await expect(el('[data-layer="L20"]')).toHaveAttribute("data-trace", "kv")
  await expect(el('[data-layer="L24"]')).toHaveAttribute("data-trace", "index")
  await expect(el('[data-band="24"] [data-layer]')).toHaveCount(4)
  await expect(el("[data-dependency]")).toHaveCount(2)
  await el('[aria-label="L14"]').focus()
  await click('[aria-label="固定预览"]')
  await page.mouse.move(0, 0)
  await verify('[role="dialog"][data-preview="L14"]', "Engram")
  await page.keyboard.press("Escape")
  await el(".legend").getByText("术语", { exact: true }).click()
  await verify(".legend dialog[open]", "计算 Top-K")
  await expect(el(".legend dialog[open]")).not.toContainText(/Causal Encoder|Decoder/)
  await page.keyboard.press("Escape")
  await layer(39)
  await page.getByRole("button", { name: "下一层", exact: true }).click()
  await verify(".pickLayer", "Stage 0")
  await el(".phase").getByRole("button", { name: "Prefill", exact: true }).click()
  await page.getByRole("button", { name: "上一层", exact: true }).click()
  await verify(".pickLayer", "Layer 39")
  await expect(page).toHaveURL((url) => url.hash === "#/dsv41/layer/39")
  await click(".logo")
  await expect(el(".homePage")).toBeVisible()
})

test("Kimi 固定预览与悬停卡片不重叠", async ({ page, settle }) => {
  const { el, click } = explorer(page)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto("#/kimi-k31-pro?focus=all")
  await expect(el("[data-layer=L82]")).toBeVisible()
  await settle()
  const tile = (i) => el(`[data-layer=L${i}] .target`)
  await tile(19).hover()
  await click('[aria-label="固定预览"]')
  const pinned = el("[data-preview=L19][role=dialog]")
  await expect(pinned).toBeVisible()
  await settle()
  await expect(el("[data-preview]")).toHaveCount(1)
  const fixed = await pinned.boundingBox()
  for (const i of [82, 20]) {
    await tile(i).hover()
    const live = el(`[data-preview=L${i}][role=group]`)
    await expect(live).toBeVisible()
    await settle()
    assert.deepEqual(await pinned.boundingBox(), fixed)
    const box = await live.boundingBox()
    assert.ok(
      box.x + box.width <= fixed.x ||
        box.x >= fixed.x + fixed.width ||
        box.y + box.height <= fixed.y ||
        box.y >= fixed.y + fixed.height,
      "preview cards overlap",
    )
  }
  await page.mouse.move(0, 0)
  await expect(el("[data-preview][role=group]")).not.toBeAttached()
  await expect(pinned).toBeVisible()
  await tile(82).press("p")
  await expect(el("[data-preview=L82][role=dialog]")).toBeVisible()
  await expect(el("[data-preview]")).toHaveCount(1)
  await page.keyboard.press("Escape")
  await expect(el("[data-preview]")).not.toBeAttached()
})

test("滚轮滚动、组合键缩放与分区双击", async ({ page, settle }) => {
  const { el, zoomValue } = explorer(page)
  // Verify the actual scroll surface, even after a modified wheel event zooms the drawing.
  await page.setViewportSize({ width: 768, height: 800 })
  for (const route of ["dsv41", "kimi-k31-pro?focus=all"]) {
    await page.goto("#/" + route)
    await expect(el("[data-layer=L39]")).toBeVisible()
    await settle()
    const terms = await el(".legend").getByText("术语", { exact: true }).boundingBox()
    assert.ok(terms && terms.y + terms.height <= 800)
  }
  const scroller = el(".canvasViewport")
  const scrollTop = () => scroller.evaluate((node) => node.scrollTop)
  const topBar = await el(".boardBar").boundingBox()
  const scrollBox = await scroller.boundingBox()
  assert.ok(topBar.y + topBar.height <= scrollBox.y + 1)
  await page.mouse.move(375, 320)
  const beforeWheel = await zoomValue()
  await page.mouse.wheel(0, 150)
  await expect.poll(scrollTop).toBeGreaterThan(0)
  assert.equal(await zoomValue(), beforeWheel)
  await page.keyboard.down("Control")
  await page.mouse.wheel(0, -36)
  await page.keyboard.up("Control")
  await expect.poll(zoomValue).not.toBe(beforeWheel)
  const enlarged = await zoomValue()
  const lastY = await scrollTop()
  await page.mouse.wheel(0, 140)
  await expect.poll(scrollTop).toBeGreaterThan(lastY)
  assert.equal(await zoomValue(), enlarged)
  assert.deepEqual(await el(".boardBar").boundingBox(), topBar)

  await page.goto("#/kimi-k31-pro?focus=84")
  await expect(el("[data-depth='7']")).toBeVisible()
  await settle()
  const busClear = await el("[data-mechanism=blocks]").evaluate((strip) => {
    const bus = strip.querySelector("[data-depth] > circle").getBoundingClientRect()
    const fold = [...strip.querySelectorAll(":scope > g > path")].find(
      (path) => path.getBoundingClientRect().width > 300,
    )
    return fold && fold.getBoundingClientRect().left > bus.right + 6
  })
  assert.ok(busClear)
  await el("[data-layer=L85] .target").dblclick()
  await expect(page).toHaveURL(/layer\/85$/)
})
