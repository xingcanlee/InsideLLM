import { chromium, firefox, webkit } from "@playwright/test"
import assert from "node:assert/strict"

const engine = process.env.ENGINE || "chromium"
const browser = await { chromium, firefox, webkit }[engine].launch({
  channel: process.env.CHROME_CHANNEL || undefined,
})
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, hasTouch: true })
  const problems = []
  const base = process.env.APP_URL || new URL("../dist/LLMInside.html", import.meta.url).href
  page.on("pageerror", (e) => problems.push(e.message))
  page.on("request", (req) => {
    const url = new URL(req.url())
    if (url.protocol.startsWith("http") && url.origin !== new URL(base).origin) problems.push(url.href)
  })
  page.setDefaultTimeout(4500)
  const el = (s) => page.locator(s)
  const click = (s) => el(s).first().click()
  const read = () => el(".reading").innerText()
  const step = (id) => click(`[data-step="${id}"]`)
  const layer = (i) => click(`[aria-label="L${i}"]`)
  const model = async (id) => {
    await el(".modelName").selectOption(id)
    await page.waitForURL((url) => url.hash.startsWith("#/" + id + "/"))
  }
  const verify = async (selector, pattern) => {
    await el(selector).filter({ hasText: pattern }).first().waitFor({ state: "attached" })
  }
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
    assert.deepEqual(overflow, [], "overflow at " + w)
  }
  await page.clock.install()
  await page.goto(base)
  await verify(".reading", "Engram")
  const fonts = await page.evaluate(async () => {
    await document.fonts.ready
    return Array.from(document.fonts)
      .filter((font) => font.status === "loaded")
      .map((font) => font.family.replaceAll('"', ""))
  })
  assert(fonts.includes("Inter") && fonts.includes("JetBrains Mono"))
  assert.equal(await el(".strip button").count(), 40)
  await click(".hashBank button:last-child")
  assert.match(await read(), /16–23/)
  await click(".mask input")
  assert.match(await read(), /gate = 0/)
  await click("nav button:nth-child(3)")
  await click(".fusion summary")
  for (const [i, value] of ["A3", "no", "yes"].entries())
    await el(".fusion select").nth(i).selectOption(value)
  await verify(".fusion", "fused_engram_gate_a3")
  await page.reload()
  await verify(".fusion", "fused_engram_gate_a3")
  await click(".graphSwitch")
  await verify(".implementation", "fused_engram_gate_a3")
  assert.equal(await el(".mapped").count(), 4)
  await click('[aria-label="关闭算子图"]')
  await click('[aria-label="重置"]')
  await click(".play")
  for (let i = 1; i <= 6; i++) {
    await page.clock.runFor(2200)
    assert.equal(await el(".node").nth(i).getAttribute("aria-pressed"), "true")
  }
  assert.match(await el(".play").innerText(), /逐步演示/)
  await click(".comb button:nth-child(2)")
  assert.match(await read(), /写回/)
  await click(".attMaps button:last-child")
  assert.match(await read(), /2046/)
  await click(".samples button:last-child")
  assert.match(await read(), /2047/)
  await el(".samples input").fill("0")
  await el(".samples input").press("Enter")
  await verify(".reading", "还没有完整的压缩槽")
  await click('[aria-label="重置"]')
  assert.equal(await el(".experts button").count(), 384)
  assert.equal(await el(".experts .routed").count(), 6)
  await click(".experts button.routed")
  assert.match(await read(), /示例选中/)
  await el(".expertPick input").fill("111")
  await el(".expertPick input").press("Enter")
  assert.equal(await el(".experts .chosen").getAttribute("aria-label"), "专家 111")
  await click('[aria-label="共享专家"]')
  assert.match(await read(), /共享分支/)
  await click("nav button:nth-child(2)")
  assert.match(await read(), /down_proj/)
  await layer(26)
  await click(".attMaps button:last-child")
  assert.match(await read(), /间接候选/)
  await click(".refs button:nth-child(2)")
  await verify("h1", "Layer 24")
  await page.goBack()
  await verify("h1", "Layer 26")
  await click(".graphSwitch")
  await click('[data-op="topk"]')
  await page.reload()
  await verify(".ports h2", "Top-K · L24")
  await click(".ports button")
  await verify("h1", "Layer 24")
  await click(".pickLayer")
  await el(".filterList").getByText("重选", { exact: true }).click()
  assert.equal(await el(".pickList button").count(), 4)
  await click(".pickList button")
  await click(".draftSwitch")
  await verify(".reading", "DSpark")
  await click(".phase button")
  await click('[aria-label="DS2"]')
  assert.equal(await el(".node").count(), 1)
  await click(".phase button:last-child")
  await step("head")
  assert.match(await read(), /Markov/)
  await click(".draftChain div:last-child button:last-of-type")
  assert.match(await read(), /位置 5/)
  await click(".draftSwitch")
  await verify("h1", "Layer 37")
  for (const [id, n, attn, experts] of [
    ["dsv4", 43, "SWA", 256],
    ["dsv32", 61, "DSA", 0],
    ["qwen3-8b", 36, "GQA", 0],
    ["qwen3-moe", 48, "GQA", 128],
    ["qwen35-moe", 40, "GDN", 256],
    ["dsv41", 40, "CSA2", 384],
  ]) {
    await model(id)
    assert.equal(await el(".strip button").count(), n)
    assert.equal(await el(".experts button").count(), experts)
    await verify(".block.csa b", attn)
    if (id === "dsv4") {
      await layer(2)
      await verify(".block.csa b", "CSA")
      await layer(3)
      await verify(".block.csa b", "HCA")
      assert.doesNotMatch(await el(".block.csa").innerText(), /Top-K/)
    }
    if (id === "qwen35-moe") {
      await layer(3)
      await verify(".block.csa b", "GQA")
    }
    if (id === "dsv32") {
      await layer(3)
      assert.equal(await el(".experts button").count(), 256)
    }
    for (const w of [320, 390, 768, 1024, 1440]) await width(w)
  }
  await width(390)
  await el('[data-step="attn"]').tap()
  await el(".inspector.sheet").waitFor()
  await click(".openGraph")
  await el(".operatorDialog").waitFor()
  await click('[aria-label="关闭算子图"]')
  await step("ffn")
  await click(".closeSheet")
  assert(!(await el(".inspector").isVisible()))
  await click(".draftSwitch")
  await width(320)
  await click('[aria-label="DS2"]')
  await width(390)
  if (!process.env.APP_URL) {
    await page.goto(new URL("../dist/mhc.html", import.meta.url).href)
    await click(".switch button")
    assert.match(await el(".equation").innerText(), /comb\[i, 0\]/)
  }
  assert.deepEqual(problems, [])
  console.log(engine, "OK · six models, playback, source links, graphs, history, fusion, DSpark, mobile")
} finally {
  await browser.close()
}
