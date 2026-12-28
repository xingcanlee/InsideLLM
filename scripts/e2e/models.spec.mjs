import { test, expect } from "./fixtures.mjs"
import assert from "node:assert/strict"
import { explorer } from "./explorer.mjs"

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
  test(`${id} 全景、注意力与专家布局`, async ({ page, settle }) => {
    const { el, click, layer, step, model, fullMap, verify, width } = explorer(page)
    await page.goto(id === "dsv41" ? "#/qwen4-moe/layer/0/ffn" : "#/dsv41/layer/37")
    await model(id)
    await expect(el(".paper").first()).toBeVisible()
    if (["glm54", "kimi-k3", "kimi-k31-pro"].includes(id)) {
      const loop = id === "glm54"
      const toggle = (name) => el(`[data-region="${name}"] .target`)
      const first = loop ? "Loop" : "B0"
      await expect(toggle(first)).toHaveAttribute("aria-expanded", "true")
      await toggle(first).press("Enter")
      await expect(page).toHaveURL(/focus=closed/)
      await expect(el("[data-layer]")).toHaveCount(0)
      await toggle(loop ? "Loop" : "B2").click()
      await layer(27)
      await expect(page).toHaveURL(/focus=27/)
      const opened = toggle(loop ? "Loop" : "B2")
      await opened.click()
      await expect(page).toHaveURL(/focus=closed/)
      await opened.click()
      await expect(page).toHaveURL(/focus=27/)
      await page.reload()
      await expect(el('[data-layer="L27"] [aria-pressed=true]')).toBeVisible()
      await expect(el("[data-layer]")).toHaveCount(loop ? 28 : 12)
      await expect(el(loop ? "[data-feedback]" : "[data-depth='2']")).toBeVisible()
      if (!loop) await expect(el("[data-mechanism=latent]")).toBeVisible()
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
      await expect(page).toHaveURL(loop ? /layer\/27\/attn\?path=1/ : /layer\/27\/read/)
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
      await expect(page).toHaveURL(/focus=27/)
      if (!loop) {
        await click('[aria-label="查看 LatentMoE"]')
        await expect(page).toHaveURL(/layer\/27\/ffn/)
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
      await expect(page).toHaveURL(/focus=27/)
      await fullMap()
    }
    await expect(el(".paper [aria-label^=L]")).toHaveCount(n)
    await expect(el("[data-flow]")).toHaveCount(n + 3)
    assert.equal(
      await el("[data-layer] .tileOutline").evaluateAll(
        (rects) => new Set(rects.map((el) => el.getAttribute("width"))).size,
      ),
      1,
    )
    await page.mouse.move(0, 0)
    await el('[data-layer="L1"] .target').focus()
    await expect(el('[data-preview="L1"]')).toBeVisible()
    await layer(id === "dsv41" ? 14 : 0)
    await step("attn")
    await verify(".moduleCard.csa b", attn)
    if (attn === "GQA") {
      await expect(el(".phase,.samples input")).toHaveCount(0)
      await el('.samples [data-position="0"]').click()
      await verify('output[aria-label="上下文长度"]', /^1$/)
      await verify(".reading", "本层 KV 缓存元素")
      await click('[aria-label="KV 1"]')
      await page.reload()
      await expect(el('[aria-label="KV 1"]')).toHaveAttribute("aria-pressed", "true")
    }
    for (const w of [320, 390, 768, 1024, 1440]) await width(w)
    await click(".layerBack")
    await step("ffn")
    await expect(el(".experts button")).toHaveCount(experts)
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
      await expect(page).toHaveURL(/hy4\/layer\/1\/attn/)
    }
    if (id === "hy41-flash") {
      await open(1, "memory")
      await verify(".moduleCard.engram b", "Engram")
      await open(1, "read")
      await verify(".moduleCard.mhc b", "iHC")
      await open(1, "attn")
      await verify(".reading", "IndexPool")
      await click(".openGraph")
      await expect(el("[data-op=pool] math").filter({ hasText: "128" })).toBeVisible()
      await expect(el(".operatorDialog")).not.toContainText(/\\lfloor/, { useInnerText: true })
      await page.keyboard.press("Escape")
      await open(2, "attn")
      await verify(".moduleCard.csa", "64 Q / MLA")
      await open(2, "ffn")
      await verify(".moduleCard.moe b", "LatentMoE")
      await expect(el(".experts button")).toHaveCount(512)
    }
    if (id === "dsv4") {
      await open(2, "attn")
      await verify(".moduleCard.csa b", "CSA")
      await open(3, "attn")
      await verify(".moduleCard.csa b", "HCA")
      await expect(el(".moduleCard.csa")).not.toContainText(/Top-K/, { useInnerText: true })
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
      await expect(el(".experts button")).toHaveCount(896)
      await click('[aria-label="共享专家 1"]')
      await expect(el('[aria-label="共享专家 1"]')).toHaveAttribute("aria-pressed", "true")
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
      await expect(el(".experts button")).toHaveCount(256)
    }
  })
}
