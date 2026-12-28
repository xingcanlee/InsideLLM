import { checkInspection } from "./check-inspection.mjs"
import { checkWorkflows } from "./check-workflows.mjs"
import { chromium, firefox, webkit } from "@playwright/test"
import assert from "node:assert/strict"
import { checkCompare } from "./check-compare.mjs"
import { checkLayout } from "./check-layout.mjs"

const engine = process.env.ENGINE || "chromium"
const browser = await { chromium, firefox, webkit }[engine].launch({
  channel: process.env.CHROME_CHANNEL || undefined,
  // Exercise the space consumed by classic scrollbars in headless Chromium.
  ignoreDefaultArgs: engine === "chromium" ? ["--hide-scrollbars"] : undefined,
})
let server
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, hasTouch: true })
  const problems = []
  let base = process.env.APP_URL
  if (!base) {
    const { preview } = await import("vite")
    server = await preview({ preview: { host: "127.0.0.1", port: 0, open: false } })
    base = server.resolvedUrls.local[0]
  }
  page.on("pageerror", (e) => problems.push(e.message))
  page.on("request", (req) => {
    const url = new URL(req.url())
    const allowed = new Set([
      new URL(base).origin,
      "https://fonts.googleapis.com",
      "https://fonts.gstatic.com",
    ])
    if (url.protocol.startsWith("http") && !allowed.has(url.origin)) problems.push(url.href)
  })
  page.setDefaultTimeout(4500)
  const el = (s) => page.locator(s)
  const click = (s) => el(s).first().click()
  const read = () => el(".reading").innerText()
  const step = (id) => click(`[data-step="${id}"] .hotspot`)
  const layer = (i) => click(`[aria-label="L${i}"]`)
  const fullMap = async () => {
    const all = page.getByRole("button", { name: "全部层", exact: true })
    if (await all.count()) await all.click()
    await el("[data-layer=L0]").waitFor()
  }
  const model = async (id) => {
    await click(".modelName")
    await click(`[data-choice="${id}"]`)
    await page.waitForURL((url) => url.hash.split("?")[0] === "#/" + id)
  }
  const verify = async (selector, pattern) => {
    await el(selector).filter({ hasText: pattern }).first().waitFor({ state: "attached" })
  }
  const settle = async () =>
    page.evaluate(async () => {
      await document.fonts.ready
      await new Promise((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))),
      )
    })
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

  await page.goto(base)
  await el(".homePage").waitFor()
  assert.equal(await page.title(), "InsideLLM · 大模型架构可视化")
  assert.equal(await el("header .logo").innerText(), "InsideLLM")
  assert.ok(await el('link[rel="icon"]').getAttribute("href"))
  assert.equal(await el("[data-home-model]").count(), 47)
  await el('input[aria-label="搜索全部模型或机制"]').fill("IndexPool")
  assert.equal(await el("[data-home-model]").count(), 3)
  await click("a[data-home-model]")
  await el(".crumbs h1.homeMap").waitFor()
  await page.goBack()
  await el(".homePage").waitFor()
  assert.equal(await el("[data-home-model]").count(), 3)
  await page.getByRole("button", { name: "重置筛选", exact: true }).click()
  assert.equal(await el("[data-home-model]").count(), 47)
  await width(390)
  await page.getByRole("button", { name: "HY", exact: true }).click()
  assert.equal(await el("[data-home-model]").count(), 9)
  await el('input[aria-label="搜索全部模型或机制"]').fill("no-such-model")
  assert.equal(await el("[data-home-model]").count(), 0)
  assert.ok(await page.getByRole("button", { name: "进入模型全景" }).isDisabled())
  await page.getByRole("button", { name: "重置筛选", exact: true }).click()
  await page.getByRole("button", { name: "探索专题" }).click()
  await el(".choicePopup a[href*=glm54]").waitFor()
  await page.keyboard.press("Escape")
  await width(1280)
  await page.getByRole("button", { name: "进入模型全景" }).click()
  await el(".paper").first().waitFor()
  assert.deepEqual(
    await el(".controls button").evaluateAll((buttons) => buttons.map((b) => b.getAttribute("aria-label"))),
    ["Attention 原理", "架构对比", "切换主题", "复制链接"],
  )
  await el(".modelName").press("Enter")
  await el(".choicePopup [role=listbox]").waitFor()
  assert.equal(await el(".choiceItem").count(), 47)
  const search = el('input[role="combobox"]')
  await search.fill("混元")
  assert.equal(await el(".choiceItem").count(), 9)
  await search.fill("HY IndexPool")
  assert.equal(await el(".choiceItem").count(), 3)
  await search.fill("QSA")
  assert.equal(await el(".choiceItem").count(), 2)
  await search.fill("5.2")
  assert.equal(await el(".choiceItem").first().getAttribute("data-choice"), "glm52")
  await search.fill("")
  await page.keyboard.press("ArrowDown")
  await page.keyboard.press("Escape")
  await el(".choicePopup").waitFor({ state: "detached" })
  await click(".modelName")
  await el(".modelPopup").getByRole("button", { name: "GLM", exact: true }).click()
  assert.equal(await el(".choiceItem").count(), 10)
  await search.fill("IndexShare")
  assert.equal(await el(".choiceItem").count(), 3)
  await search.fill("4.7-Flash")
  await search.press("Enter")
  await verify(".modelName", "GLM-4.7-Flash")
  await model("dsv41")
  await verify(".modelName", "DeepSeek-V4.1-Flash")
  assert.equal(await el(".paper [aria-label^=L]").count(), 40)
  assert.doesNotMatch(await el(".paper").textContent(), /Causal Encoder/)
  await verify(".paper", "候选池")
  assert.equal(await el('.paper [data-cache-role="shared"]').count(), 30)
  assert.equal(await el('.paper [data-cache-slots="3"]').count(), 18)
  assert.equal(await el('.paper [data-cache-slots="6"]').count(), 20)
  assert.equal(await el('[data-role="全复用"] text').count(), 30)
  assert.doesNotMatch(await el(".paper").textContent(), /每 6 层一组|每 4 层重算/)
  await page.evaluate(() =>
    Object.defineProperty(navigator, "clipboard", { value: { writeText: async () => {} } }),
  )
  const checkFeedback = async (selector) => {
    const a = await el(".toast").boundingBox(),
      b = await el(selector).boundingBox()
    assert.ok(
      a &&
        b &&
        (a.y + a.height <= b.y || a.x + a.width <= b.x || b.x + b.width <= a.x || b.y + b.height <= a.y),
    )
  }
  await click('[aria-label="复制链接"]')
  await verify(".toast", "链接已复制")
  await checkFeedback(".pickLayer")
  const zoomValue = () => el(".zoomBar span").innerText()
  const before = await zoomValue()
  await click(".zoomBar button:nth-of-type(2)")
  assert.notEqual(await zoomValue(), before)
  await click(".zoomBar button:last-of-type")
  assert.equal(await zoomValue(), before)
  for (const [button, count, limit] of [
    [1, 16, "8%"],
    [2, 23, "500%"],
  ]) {
    const target = el(`.zoomBar button:nth-of-type(${button})`)
    await target.evaluate((b, n) => {
      for (let i = 0; i < n; i++) b.click()
    }, count)
    await verify(".zoomBar", limit)
    assert.equal(await target.isDisabled(), true)
  }
  await click(".zoomBar button:last-of-type")
  await click(".pickLayer")
  assert.equal(await el(".pickList [aria-pressed=true]").count(), 0)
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
  await el(".pickerDialog").waitFor({ state: "hidden" })
  await click(".pickLayer")
  assert.equal(await el(".pickerDialog input").inputValue(), "")
  await el(".filterList").getByText("复用 KV", { exact: true }).click()
  assert.equal(await el(".pickList button[aria-pressed]").count(), 34)
  assert.deepEqual(await groupTitles(), ["主干层 34"])
  await verify(".pickList button[aria-pressed]", "重算 Top-K")
  await el(".filterList").getByText("全复用", { exact: true }).click()
  assert.equal(await el(".pickList button[aria-pressed]").count(), 30)
  await el(".filterList").getByText("计算 KV", { exact: true }).click()
  await el(".pickerDialog").getByText("全景高亮").click()
  assert.equal(await el("[data-highlight=yes]").count(), 4)
  await page.mouse.move(0, 0)
  await el('[aria-label="L14"]').focus()
  await verify('[data-preview="L14"]', "按 2:1 压缩长程 KV")
  await el(".legend").getByText(/清除/).click()
  await el('[data-layer="L26"] .target').focus()
  await verify('[data-preview="L26"]', "复用 L24 的 Top-K")
  assert.equal(await el('[data-layer="L20"]').getAttribute("data-trace"), "kv")
  assert.equal(await el('[data-layer="L24"]').getAttribute("data-trace"), "index")
  assert.equal(await el('[data-band="24"] [data-layer]').count(), 4)
  assert.equal(await el("[data-dependency]").count(), 2)
  await el('[aria-label="L14"]').focus()
  await click('[aria-label="固定预览"]')
  await page.mouse.move(0, 0)
  await verify('[role="dialog"][data-preview="L14"]', "Engram")
  await page.keyboard.press("Escape")
  await el(".legend").getByText("术语", { exact: true }).click()
  await verify(".legend dialog[open]", "计算 Top-K")
  assert.doesNotMatch(await el(".legend dialog[open]").textContent(), /Causal Encoder|Decoder/)
  await page.keyboard.press("Escape")
  await layer(39)
  await click('[aria-label="下一层"]')
  await verify(".pickLayer", "Stage 0")
  await click(".phase button")
  await click('[aria-label="上一层"]')
  await verify(".pickLayer", "Layer 39")
  assert.equal(new URL(page.url()).hash, "#/dsv41/layer/39")
  await click(".logo")
  await el(".homePage").waitFor()
  await page.goto(base + "#/dsv41")
  await layer(14)
  await verify(".pickLayer", "Layer 14")
  assert.equal(await el(".phase,.samples").count(), 0)
  assert.equal(await el(".inspector").count(), 0)
  assert.equal(await el("[data-step]").count(), 7)
  await click("[data-step=inject]")
  await verify(".crumbs", "写回")
  await click(".layerBack")
  await click("[data-return=write] .returnHit")
  await verify(".crumbs", "写回")
  await click(".layerBack")
  const canvas = await el(".layerWorkspace .paper").elementHandle()
  await step("attn")
  await el("[data-step=attn][aria-pressed=true]").waitFor()
  await el("[role=separator]").press("ArrowLeft")
  assert.equal(await el("[role=separator]").getAttribute("aria-valuenow"), "48")
  await step("ffn")
  await el("[data-step=ffn][aria-pressed=true]").waitFor()
  assert.equal(await canvas.evaluate((node) => node.isConnected), true)
  await click('[aria-label="展开详情"]')
  await click('[aria-label="恢复分栏"]')
  await page.keyboard.press("Escape")
  await el(".detail").waitFor({ state: "detached" })
  await step("memory")
  await verify(".blockHead", "Engram")
  assert.equal(await el(".moduleCard").count(), 1)
  assert.equal(await el(".equationPanel math").count(), 1)
  assert.equal(await el(".subtitle").count(), 0)
  const fonts = await page.evaluate(async () => {
    await document.fonts.ready
    return Array.from(document.fonts)
      .filter((font) => font.status === "loaded")
      .map((font) => font.family.replaceAll('"', ""))
  })
  assert(fonts.includes("Inter") && fonts.includes("JetBrains Mono"))

  await click('.pathPreview [aria-label="4-gram"]')
  assert.match(await read(), /16 至 23/)
  await click('.mask button[data-injection="off"]')
  assert.match(await el(".equationPanel").textContent(), /0/)
  await click("nav button:nth-child(3)")
  await verify(".fusion", "Engram Gate")
  await verify(".fusion .boundary", "L13 FFN → L14 Attention")
  assert.equal(await el(".fusion .boundary").count(), 1)
  assert.equal(await el(".fusion input,.fusion button,.fusion summary").count(), 0)
  await page.reload()
  await verify(".fusion", "不可融合")
  await click(".openGraph")
  await verify(".implementation", "HBM")
  assert.equal(await el(".mapped").count(), 4)
  const gateClearance = await el('[data-op="update"]').evaluate((op) => {
    const label = op.querySelectorAll("math")[1].getBoundingClientRect()
    const product = op.querySelectorAll("circle")[1].getBoundingClientRect()
    return (product.left + product.right) / 2 - label.right
  })
  assert.ok(gateClearance > 5, "Engram gate label clears the incoming arrow")
  await click('[aria-label="关闭算子图"]')
  await click(".layerBack")
  await step("read")
  await click(".openGraph")
  await verify(".ports h2", "Weighted sum")
  assert.equal(await el('[data-op="reduce"] circle').count(), 5)
  await el('[data-op="norm"]').press("Enter")
  await verify(".opEquation", "算子公式")
  assert.equal(await el(".opEquation msqrt").count(), 1)
  await verify(".ports h2", "RMSNorm")
  await click(".ports button")
  await verify(".ports h2", "Weighted sum")
  await click(".operatorDialog .zoomBar button:nth-of-type(2)")
  await click(".operatorDialog .zoomBar button:last-of-type")
  await page.keyboard.press("Escape")
  await el(".operatorDialog").waitFor({ state: "detached" })
  await click('.pathPreview [aria-label="输出流 1"]')
  assert.match(await read(), /混合矩阵/)
  await click(".layerBack")
  await step("attn")
  await click('.pathPreview [aria-label="Top-K"]')
  await verify(".slots", "已完成 2047 个槽")
  assert.equal(await el(".samples input").count(), 0)
  await el(".samples").getByText("窗口填满").press("Enter")
  await el('.slots[data-count="128"][data-write="127"]:not([data-evicted])').waitFor()
  await el(".samples").getByText("超出 Top-K").click()
  await el('.slots[data-count="513"][data-limit="512"]').waitFor()
  await click('.samples [data-position="0"]')
  await verify(".reading", "还没有完整的压缩槽")
  await el(".samples").getByText("首次滑动").click()
  await verify('.slots[data-write="0"][data-evicted="0"]', "环形写入槽 0")
  await el(".samples").getByText("首个压缩槽").click()
  await verify(".reading", "已完成 1 个槽")
  await click("nav button:nth-child(2)")
  await verify('output[aria-label="当前位置"]', /^1$/)
  await verify('output[aria-label="上下文长度"]', /^2$/)
  await click("nav button:nth-child(1)")
  await click(".layerBack")
  await step("ffn")
  assert.equal(await el(".experts button").count(), 384)
  assert.equal(await el(".experts .routed").count(), 6)
  await click(".experts button.routed")
  assert.match(await read(), /示例选中/)
  await click('.experts button[aria-label="专家 110"]')
  await el(".experts .chosen").press("ArrowRight")
  assert.equal(await el(".experts .chosen").getAttribute("aria-label"), "专家 111")
  await click('[aria-label="共享专家"]')
  assert.match(await read(), /共享分支/)
  await click("nav button:nth-child(2)")
  assert.match(await read(), /Down 投影/)
  await click(".homeMap")
  await layer(26)
  await step("attn")
  await click('.pathPreview [aria-label="Top-K"]')
  assert.match(await read(), /间接候选/)
  await click(".refs button:nth-child(2)")
  await verify(".layerBack", "Layer 24")
  assert.equal(new URL(page.url()).hash, "#/dsv41/layer/24/attn?path=1")
  await page.goBack()
  await verify(".layerBack", "Layer 26")
  await click(".openGraph")
  await click('[data-op="topk"]')
  await page.reload()
  await verify(".ports h2", "Top-K from L24")
  await click(".ports .jumpSource")
  await verify(".layerBack", "Layer 24")
  await click(".layerBack")
  await click(".pickLayer")
  const picker = await el(".pickerDialog").boundingBox()
  const viewport = page.viewportSize()
  assert.ok(
    picker &&
      viewport &&
      Math.abs(picker.x + picker.width / 2 - viewport.width / 2) < 2 &&
      Math.abs(picker.y + picker.height / 2 - viewport.height / 2) < 2,
    "layer picker is centered",
  )
  await el(".filterList").getByText("重算 Top-K", { exact: true }).click()
  assert.equal(await el(".pickList button[aria-pressed]").count(), 4)
  await click(".pickList button[aria-pressed]")
  await click(".homeMap")
  await click('[aria-label="DS0"]')
  await step("taps")
  await verify(".blockHead", "DSpark")
  await click(".homeMap")
  await click('[aria-label="DS2"]')
  await click(".phase button")
  await el('[data-step="head"]').waitFor({ state: "detached" })
  assert.equal(await el("[data-step]").count(), 1)
  await click(".phase button:last-child")
  await step("head")
  await verify(".blockHead", "Markov")
  await click(".draftChain div:last-child button:last-of-type")
  assert.match(await read(), /位置 5/)
  await click(".draftChain div:first-child button")
  await verify(".layerBack", "Layer 37")
  for (const [id, n, attn, experts] of [
    ["hy3", 80, "GQA", 0],
    ["hy4", 78, "DSA", 0],
    ["hy41-flash", 42, "DSA", 0],
    ["dsv4", 43, "SWA", 256],
    ["dsv32", 61, "DSA", 0],
    ["qwen3-8b", 36, "GQA", 0],
    ["qwen3-moe", 48, "GQA", 128],
    ["qwen35-moe", 40, "GDN", 256],
    ["minimax-m2", 62, "GQA", 256],
    ["glm45-air", 46, "GQA", 0],
    ["glm47-flash", 47, "MLA", 0],
    ["glm51", 78, "DSA", 0],
    ["glm52", 78, "DSA", 0],
    ["minimax-m3", 60, "GQA", 0],
    ["qwen36-27b", 64, "GDN", 0],
    ["qwen38-next", 48, "GDN", 512],
    ["dsv4-pro-0813", 61, "HCA", 384],
    ["dsv41-1017", 40, "SWA", 384],
    ["glm53", 78, "DSA", 0],
    ["glm54", 78, "DSA", 0],
    ["kimi-k26", 61, "MLA", 0],
    ["kimi-k3", 93, "KDA", 0],
    ["kimi-k31-pro", 93, "KDA", 0],
    ["minimax-m31-flash", 60, "MSA", 0],
    ["qwen4-moe", 40, "GDN", 256],
    ["dsv41", 40, "CSA2", 384],
  ]) {
    await model(id)
    await el(".paper").first().waitFor()
    if (["glm54", "kimi-k3", "kimi-k31-pro"].includes(id)) {
      const loop = id === "glm54"
      const toggle = (name) => el(`[data-region="${name}"] .target`)
      const first = loop ? "Loop" : "B0"
      assert.equal(await toggle(first).getAttribute("aria-expanded"), "true")
      await toggle(first).press("Enter")
      await page.waitForURL(/focus=closed/)
      assert.equal(await el("[data-layer]").count(), 0)
      await toggle(loop ? "Loop" : "B2").click()
      await layer(27)
      await page.waitForURL(/focus=27/)
      const opened = toggle(loop ? "Loop" : "B2")
      await opened.click()
      await page.waitForURL(/focus=closed/)
      await opened.click()
      await page.waitForURL(/focus=27/)
      await page.reload()
      await el('[data-layer="L27"] [aria-pressed=true]').waitFor()
      assert.equal(await el("[data-layer]").count(), loop ? 28 : 12)
      await el(loop ? "[data-feedback]" : "[data-depth='2']").waitFor()
      if (!loop) await el("[data-mechanism=latent]").waitFor()
      for (const w of [320, 390, 768, 1280]) {
        await width(w)
        await settle()
        await verify("[data-terminal=embedding]", "Embedding")
        await verify("[data-terminal=output]", "LM head")
        await verify("[data-terminal=output]", "Logits")
        assert.ok(
          await el("[data-region]").evaluateAll((nodes) =>
            nodes.every((node) => {
              const [title, range] = node.querySelectorAll("text")
              return (
                title.getAttribute("x") === range.getAttribute("x") &&
                title.getBoundingClientRect().right + 1 <
                  node.querySelector("path").getBoundingClientRect().left
              )
            }),
          ),
          id + " region label spacing at " + w,
        )
        if (!loop && w === 768) {
          // Firefox includes the active/hover outline in client bounds. Measure the tile origins.
          const blocks = await el("[data-region] .tileOutline").evaluateAll((nodes) =>
            nodes.map((n) => n.getScreenCTM().f),
          )
          assert.equal(new Set(blocks).size, 2)
          assert.equal(blocks[0], blocks[3])
        }
      }
      await page.setViewportSize({ width: 1440, height: 900 })
      await settle()
      const footer = await el(".legend").boundingBox()
      const panels = await el("[data-region-view] .target > .note").evaluateAll((notes) =>
        notes.map((note) => {
          const text = note.getBoundingClientRect(),
            arrow = note.nextElementSibling.getBoundingClientRect()
          return {
            offset: Math.abs(text.y + text.height / 2 - arrow.y - arrow.height / 2),
            bottom: note.parentElement.querySelector(".tileOutline").getBoundingClientRect().bottom,
          }
        }),
      )
      assert.equal(panels.length, 2)
      assert.ok(
        panels.every(({ offset, bottom }) => offset < 1 && bottom < footer.y),
        id + " comparison panel alignment",
      )
      await click(loop ? '[aria-label="查看 第二轮 · 双缓存"]' : '[aria-label="查看 AttnRes"]')
      await page.waitForURL(loop ? /layer\/27\/attn\?path=1/ : /layer\/27\/read/)
      if (loop) {
        await verify(".moduleCard", "联合 Softmax")
        await page.getByRole("button", { name: "第一轮 · DSA" }).click()
        await verify(".moduleCard", "复用 L26 索引")
      }
      if (loop) {
        await page.getByRole("button", { name: /Damp Gate.*查看公式/ }).click()
        await verify("dialog[open]", "首轮混合结果返回 L26")
        await page.keyboard.press("Escape")
        await page.getByRole("button", { name: /Damp Gate.*查看循环/ }).click()
      } else await click(".homeMap")
      await page.waitForURL(/focus=27/)
      if (!loop) {
        await click('[aria-label="查看 LatentMoE"]')
        await page.waitForURL(/layer\/27\/ffn/)
        await verify(".moduleCard", "LatentMoE")
        await page.getByRole("button", { name: "张量", exact: true }).click()
        await verify(".measure", "29,778,509,824")
        await click(".measure summary")
        await verify(".measure", "711,983,104")
        await click(".homeMap")
      }
      await fullMap()
      for (const size of [
        { width: 1440, height: 900 },
        { width: 768, height: 800 },
      ]) {
        await page.setViewportSize(size)
        await settle()
        const before = await el(".legend").boundingBox()
        assert.ok(before.y + before.height <= size.height)
        await el(".canvasViewport").evaluate((n) => (n.scrollTop = n.scrollHeight))
        assert.deepEqual(await el(".legend").boundingBox(), before)
      }
      await width(1280)
      await page.getByRole("button", { name: "分区", exact: true }).click()
      await page.waitForURL(/focus=27/)
      await fullMap()
    }
    assert.equal(await el(".paper [aria-label^=L]").count(), n)
    assert.equal(await el("[data-flow]").count(), n + 3)
    assert.equal(
      await el("[data-layer] .tileOutline").evaluateAll(
        (rects) => new Set(rects.map((el) => el.getAttribute("width"))).size,
      ),
      1,
    )
    await page.mouse.move(0, 0)
    await el('[data-layer="L1"] .target').focus()
    await el('[data-preview="L1"]').waitFor()
    await layer(id === "dsv41" ? 14 : 0)
    await step("attn")
    await verify(".moduleCard.csa b", attn)
    if (attn === "GQA") {
      assert.equal(await el(".phase,.samples input").count(), 0)
      await el('.samples [data-position="0"]').click()
      await verify('output[aria-label="上下文长度"]', /^1$/)
      await verify(".reading", "本层 KV 缓存元素")
      await click('[aria-label="KV 1"]')
      await page.reload()
      assert.equal(await el('[aria-label="KV 1"]').getAttribute("aria-pressed"), "true")
    }
    for (const w of [320, 390, 768, 1024, 1440]) await width(w)
    await click(".layerBack")
    await step("ffn")
    assert.equal(await el(".experts button").count(), experts)
    for (const w of [320, 390, 1440]) await width(w)
    const open = async (i, part) => {
      await click(".homeMap")
      await fullMap()
      await layer(i)
      await step(part)
    }
    if (id === "hy4") {
      await open(3, "attn")
      await el(".reading").getByRole("button", { name: "Top-K · L1" }).click()
      await page.waitForURL(/hy4\/layer\/1\/attn/)
    }
    if (id === "hy41-flash") {
      await open(1, "memory")
      await verify(".moduleCard.engram b", "Engram")
      await open(1, "read")
      await verify(".moduleCard.mhc b", "iHC")
      await open(1, "attn")
      await verify(".reading", "IndexPool")
      await click(".openGraph")
      await el("[data-op=pool] math").filter({ hasText: "128" }).waitFor()
      assert.doesNotMatch(await el(".operatorDialog").innerText(), /\\lfloor/)
      await page.keyboard.press("Escape")
      await open(2, "attn")
      await verify(".moduleCard.csa", "64 Q / MLA")
      await open(2, "ffn")
      await verify(".moduleCard.moe b", "LatentMoE")
      assert.equal(await el(".experts button").count(), 512)
    }
    if (id === "dsv4") {
      await open(2, "attn")
      await verify(".moduleCard.csa b", "CSA")
      await open(3, "attn")
      await verify(".moduleCard.csa b", "HCA")
      assert.doesNotMatch(await el(".moduleCard.csa").innerText(), /Top-K/)
    }
    if (id === "qwen4-moe") {
      await open(1, "memory")
      await verify(".moduleCard.engram b", "PLE")
      await open(3, "attn")
      await verify(".moduleCard.csa b", "QSA")
    }
    if (id === "glm54") {
      await open(26, "attn")
      await verify(".reading", "第二轮")
    }
    if (id === "kimi-k3" || id === "kimi-k31-pro") {
      await open(3, "attn")
      await verify(".moduleCard.csa b", id === "kimi-k3" ? "MLA" : "DSA")
      await open(1, "ffn")
      assert.equal(await el(".experts button").count(), 896)
      await click('[aria-label="共享专家 1"]')
      assert.equal(await el('[aria-label="共享专家 1"]').getAttribute("aria-pressed"), "true")
    }
    if (id === "glm53") {
      await open(3, "attn")
      await verify(".moduleCard.csa", "L2")
    }
    if (id === "qwen35-moe") {
      await open(3, "attn")
      await verify(".moduleCard.csa b", "GQA")
    }
    if (id === "dsv32") {
      await open(3, "ffn")
      assert.equal(await el(".experts button").count(), 256)
    }
  }
  await click(".layerBack")
  await width(390)
  await el('[data-step="attn"] .hotspot').tap()
  await el(".inspector").waitFor()
  await click(".openGraph")
  await el(".operatorDialog").waitFor()
  await click('[aria-label="关闭算子图"]')
  await click(".layerBack")
  await step("ffn")
  await page.goBack()
  await el(".paper").first().waitFor()
  await click(".homeMap")
  await width(320)
  await verify('[data-layer="L14"]', "算 KV + Top-K")
  await verify('[data-layer="L14"]', "Engram")
  await el('[aria-label="L14"]').tap()
  await verify('[data-preview="L14"]', "Engram")
  await page.keyboard.press("Escape")
  await click('[aria-label="DS2"]')
  await width(390)
  await width(1280)
  for (const [route, id] of [
    ["layer/2/write", "post"],
    ["layer/14/memory", "gate"],
    ["layer/14/attn", "index-score"],
    ["layer/24/attn", "candidates"],
    ["layer/26/attn", "topk"],
    ["layer/14/ffn", "shared"],
    ["dspark/0/taps", "mean37"],
    ["dspark/0/attn", "cache"],
    ["dspark/2/head", "confidence"],
  ]) {
    const phase = id === "cache" ? "&phase=prefill" : ""
    await page.goto(base + "#/dsv41/" + route + "?op=root" + phase)
    const op = el(`.flowNode[data-op="${id}"]`)
    await op.waitFor()
    await op.click()
    await el(`.flowNode[data-op="${id}"][aria-pressed=true]`).waitFor()
    assert.equal(await el(".ports h2").innerText(), await op.getAttribute("aria-label"))
    if (id === "confidence") assert.match(await el(".ports").innerText(), /Concat/)
    if (id === "cache") await el('[data-op="kv-rope"]').waitFor()
    await page.keyboard.press("Escape")
    await el(".operatorDialog").waitFor({ state: "detached" })
  }
  await page.goto(base + "#/qwen4-moe/layer/34/ffn?op=aggregate")
  await verify(".ports h2", "Weighted sum")
  await verify(".repeatGroup", "Routed expert")
  await verify(".ports", "路由专家输出")
  await click(".ports button:nth-child(2)")
  await verify(".ports h2", "Down projection")
  await verify(".ports", "专家组输出维度")
  await page.goto(base + "#/dsv41/dspark/2/head")
  await click(".phase button")
  await verify(".toast", "仅在 Decode")
  await checkFeedback(".phase")
  await verify(".crumbs", "SWA")
  await page.goto(base + "#/dsv41/layer/24/attn?op=root")
  await el("[data-op=index-score]").press("Enter")
  await verify(".ports h2", "Indexer score")
  await verify(".ports", "Head weights")
  // Compare screen positions rather than zoom percentages: the overview
  // changes its row layout and viewBox at different viewport widths.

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
      assert.equal(await tab.getAttribute("aria-pressed"), "true")
      const end = await nav.boundingBox()
      for (const key of ["x", "y", "width"])
        assert.ok(
          Math.abs(start[key] - end[key]) < 1,
          page.url() + " unstable tabs " + key + " " + start[key] + " to " + end[key],
        )
    }
  }
  for (const route of [
    "dsv41/layer/14/attn",
    "dsv41/layer/0/ffn",
    "qwen4-moe/layer/34/ffn",
    "glm53/layer/0/ffn",
    "minimax-m31-flash/layer/3/ffn",
  ]) {
    const id = route.split("/")[0]
    await page.goto(base + "#/" + id)
    await el("[data-layer=L0]").waitFor()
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
    await page.goto(base + "#/" + route)
    await el(".moduleBody").waitFor()
    await checkTabs()
    await click('[aria-label="展开详情"]')
    await checkTabs()
    await click('[aria-label="恢复分栏"]')
    await width(768)
    await checkTabs()
    await width(390)
    await checkTabs()
    await width(1280)
  }
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto(base + "#/kimi-k31-pro?focus=all")
  await el("[data-layer=L82]").waitFor()
  await settle()
  const tile = (i) => el(`[data-layer=L${i}] .target`)
  await tile(19).hover()
  await click('[aria-label="固定预览"]')
  const pinned = el("[data-preview=L19][role=dialog]")
  await pinned.waitFor()
  await settle()
  assert.equal(await el("[data-preview]").count(), 1)
  const fixed = await pinned.boundingBox()
  for (const i of [82, 20]) {
    await tile(i).hover()
    const live = el(`[data-preview=L${i}][role=group]`)
    await live.waitFor()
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
  await el("[data-preview][role=group]").waitFor({ state: "detached" })
  assert.equal(await pinned.isVisible(), true)
  await tile(82).press("p")
  await el("[data-preview=L82][role=dialog]").waitFor()
  assert.equal(await el("[data-preview]").count(), 1)
  await page.keyboard.press("Escape")
  await el("[data-preview]").waitFor({ state: "detached" })
  await page.goto(base + "#/kimi-k31-pro/layer/27/ffn?op=latent-in")
  for (const [id, tex] of Object.entries({ "latent-in": "Pd", "latent-out": "Pu", up: "Wu", down: "Wd" })) {
    assert.equal(await el(`[data-op="${id}"] math`).first().textContent(), tex)
  }

  // Module navigation, including the split layer selector and expanded cross-layer links.
  await page.goto(base + "#/dsv41/layer/14/attn")
  await click('[aria-label="展开详情"]')
  await click('[aria-label="下一层"]')
  await page.waitForURL(/layer\/15\/attn$/)
  await click(".pickLayer")
  await el(".pickList").getByText("L26", { exact: true }).click()
  await page.waitForURL(/layer\/26\/attn$/)
  await click(".refs button:nth-child(2)")
  await page.waitForURL(/layer\/24\/attn$/)
  await el('[aria-label="恢复分栏"]').waitFor()
  await click(".openGraph")
  await el(".operatorDialog").waitFor()
  await page.keyboard.press("ArrowRight")
  await page.mouse.click(2, 2)
  await el(".operatorDialog").waitFor({ state: "detached" })
  await el('[aria-label="恢复分栏"]').waitFor()
  await el('.samples [data-position="0"]').press("Space")
  await verify('output[aria-label="当前位置"]', /^0$/)
  assert.match(page.url(), /layer\/24\/attn/)
  await el(".openGraph").focus()
  for (const [key, id] of [
    ["ArrowRight", "inject"],
    ["ArrowLeft", "attn"],
    ["[", "read"],
    ["]", "attn"],
  ]) {
    await page.keyboard.press(key)
    await page.waitForURL((url) => url.hash.split("?")[0] === "#/dsv41/layer/24/" + id)
  }
  await page.goto(base + "#/dsv41/layer/14/memory")
  await click('[aria-label="下一层"]')
  await page.waitForURL(/layer\/15$/)
  await verify(".toast", "Engram")

  await page.goto(base + "#/qwen3-8b/layer/0/mix")
  await verify(".moduleCard b", "RMSNorm")
  await verify(".crumbs", "RMSNorm")
  await page.goto(base + "#/glm54/layer/26/attn?tab=1")
  await verify(".reading", "26, 54")
  await page.goto(base + "#/kimi-k31-pro/layer/0/ffn")
  await el(".inlineWeights math").last().waitFor()
  await settle()
  assert.ok(
    await el(".inlineWeights").evaluate((svg) => {
      const label = Array.from(svg.querySelectorAll("math")).find((n) => n.textContent === "Wd")
      return label && label.getBoundingClientRect().bottom < svg.getBoundingClientRect().bottom
    }),
  )
  await page.getByRole("button", { name: "实现", exact: true }).click()
  await verify(".links", "KimiMLP")
  await verify(".reading", "MXFP4")
  assert.equal(await el(".fusion .boundary").count(), 0)
  assert.doesNotMatch(await read(), /上方实现|尚未建立可判定/)
  await page.goto(base + "#/dsv41/layer/14/read?view=fusion&target=a3&cube=no&device=A3")
  await page.waitForURL(/#\/dsv41\/layer\/14\/read\?tab=2$/)
  await verify(".fusion .boundary", "不可融合")
  await click(".openGraph")
  await verify(".implementation", "Engram")
  assert.equal(await el(".mapped").count(), 0)
  await page.keyboard.press("Escape")
  await page.goto(base + "#/dsv41/layer/14/ffn?tab=2")
  await verify(".fusion", "专家直写")
  assert.equal(await el(".fusion .boundary").count(), 2)
  assert.doesNotMatch(await el(".fusion").innerText(), /待判断|未知|L13 FFN/)
  await page.goto(base + "#/glm54/layer/26/attn?tab=2")
  await verify(".links", "SGLang · 技术说明")
  await verify(".links", "SGLang · PR 源码")
  const glmSource = await el(".links a[href*='/sgl-project/sglang/blob/']").first().getAttribute("href")
  assert.match(glmSource, /\/sgl-project\/sglang\/blob\/[0-9a-f]{40}\/.*\.py#L\d+/)
  await page.goto(base + "#/qwen35-27b/layer/0/attn?tab=2")
  await verify(".links", "QwenGatedDeltaNetAttention")
  const npu = el('.links [data-backend="Ascend"]')
  await verify(".links", "vLLM Ascend")
  await verify(".links", "AscendGatedDeltaNetAttention")
  await npu.locator("summary").click()
  await verify(".links", "enable_dense_sp")
  assert.match(
    await npu.locator("a").first().getAttribute("href"),
    /vllm-ascend\/blob\/[0-9a-f]{40}\/vllm_ascend\/attention\/gdn\.py#L\d+-L\d+/,
  )
  await verify(".links", "Qwen3_5GatedDeltaNet")

  // Verify the actual scroll surface, even after a modified wheel event zooms the drawing.
  await page.setViewportSize({ width: 768, height: 800 })
  for (const route of ["dsv41", "kimi-k31-pro?focus=all"]) {
    await page.goto(base + "#/" + route)
    await el("[data-layer=L39]").waitFor()
    await settle()
    const terms = await el(".legend").getByText("术语", { exact: true }).boundingBox()
    assert.ok(terms && terms.y + terms.height <= 800)
  }
  const scroller = el(".canvasViewport")
  const topBar = await el(".boardBar").boundingBox()
  const scrollBox = await scroller.boundingBox()
  assert.ok(topBar.y + topBar.height <= scrollBox.y + 1)
  await page.mouse.move(375, 320)
  const beforeWheel = await zoomValue()
  await page.mouse.wheel(0, 150)
  await page.waitForFunction(() => document.querySelector(".canvasViewport").scrollTop > 0)
  assert.equal(await zoomValue(), beforeWheel)
  await page.keyboard.down("Control")
  await page.mouse.wheel(0, -36)
  await page.keyboard.up("Control")
  await settle()
  const enlarged = await zoomValue()
  assert.notEqual(enlarged, beforeWheel)
  const lastY = await scroller.evaluate((n) => n.scrollTop)
  await page.mouse.wheel(0, 140)
  await page.waitForFunction((y) => document.querySelector(".canvasViewport").scrollTop > y, lastY)
  assert.equal(await zoomValue(), enlarged)
  assert.deepEqual(await el(".boardBar").boundingBox(), topBar)

  await page.goto(base + "#/kimi-k31-pro?focus=84")
  await el("[data-depth='7']").waitFor()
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
  await page.waitForURL(/layer\/85$/)
  // Verify Attention Lab across all 10 scenes, model binding, zero native <select>, and Temml math.
  await page.setViewportSize({ width: 1280, height: 860 })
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
    await page.goto(base + "#/lab/" + scene)
    await el("[data-attention-lab]").waitFor()
    await settle()
    const stats = await page.evaluate(() => ({
      selects: document.querySelectorAll("select").length,
      math: document.querySelectorAll("math").length,
      hasHeader: !!document.querySelector("header .logo"),
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    }))
    assert.doesNotMatch(await el("[data-attention-lab] .boardBar").innerText(), /批量 B|上下文 N|色块示意/)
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
    const shape = () =>
      el("[data-attention-lab] .paper math").evaluateAll((nodes) =>
        nodes.map((node) => node.textContent).filter((text) => text.includes("×")),
      )
    await mode.getByRole("button", { name: "符号" }).click()
    assert.ok(
      (await shape()).some((text) => text.startsWith("B×")),
      "missing batch axis in " + scene,
    )
    await mode.getByRole("button", { name: "数值" }).click()
    assert.ok(
      (await shape()).some((text) => text.startsWith("1×")),
      "missing numeric shape in " + scene,
    )
    assert.ok(!(await shape()).some((text) => text.startsWith("B×")), "mixed shape modes in " + scene)
    await mode.getByRole("button", { name: "符号" }).click()
    assert.equal(stats.selects, 0, "native <select> found in " + scene)
    assert.ok(stats.math > 0, "missing Temml <math> in " + scene)
    assert.equal(stats.hasHeader, true, "missing global Switcher in " + scene)
    assert.ok(stats.overflow <= 2, "horizontal overflow in " + scene + ": " + stats.overflow)
  }
  await page.goto(base + "#/lab/dense")
  await el("[data-attention-lab] .paper").waitFor()
  assert.doesNotMatch(await el("[data-attention-lab] .paper").textContent(), /架构基线|Prefill 并行阶段/)
  await click('[aria-label="上一步"]')
  await page.getByRole("button", { name: "推演详情" }).click()
  await verify('dialog[open] [aria-current="step"]', "Softmax")
  await el('dialog[open] [aria-current="step"] math').first().waitFor()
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
  assert.equal(await customLength.isVisible(), false)
  await verify('dialog[open] [aria-label="上下文长度预设"]', "1")
  await click("#lab-panel-memory summary")
  await customLength.fill("4095")
  await customLength.press("Enter")
  await verify("dialog[open]", "4,095")
  await el("dialog[open] summary:focus").waitFor()
  await page.keyboard.press("Space")
  assert.equal(await customLength.isVisible(), false)
  await page.keyboard.press("Escape")
  await page.getByRole("button", { name: "Decode", exact: true }).click()
  await page.getByRole("group", { name: "张量维度" }).getByRole("button", { name: "数值" }).click()
  await verify('[data-inspect-id="mha-k"]', "1×32×1×128")
  await verify('[data-inspect-id="mha-kcache"]', "1×32×4095×128")
  await el('[data-inspect-id="mha-kcache"]').press("Enter")
  await el('[aria-label="聚焦固定图元"]').waitFor()
  await page.getByRole("button", { name: "符号", exact: true }).click()
  await el('[aria-label="聚焦固定图元"]').waitFor()
  await page.keyboard.press("Escape")
  await page.getByRole("button", { name: "推演详情" }).click()
  await el("dialog[open] summary").filter({ hasText: "张量维度对照" }).click()
  await verify("#lab-panel-formula dl", "N=4095")
  await page.keyboard.press("Escape")
  await page.goto(base + "#/dsv41/layer/24/attn")
  await el(".modulePanel").waitFor()
  await page.getByRole("button", { name: "原理推演" }).first().click()
  await page.waitForURL(/#\/lab\/dsv41\/layer\/24/)
  await el("[data-attention-lab]").waitFor()
  assert.equal(await el("select").count(), 0)
  await page.getByRole("button", { name: "返回" }).click()
  await page.waitForURL(/#\/dsv41\/layer\/24\/attn/)

  await checkLayout(page, base, settle)
  await checkCompare(page, base, settle)
  await checkWorkflows(page, base, settle)
  await checkInspection(page, base, settle)
  assert.deepEqual(problems, [])
  console.log(
    engine,
    "OK / 47-model catalog, attention lab (10 scenes), comparison, canvas, source links, graphs, history, fusion, DSpark, mobile",
  )
} finally {
  await server?.close()
  await browser.close()
}
