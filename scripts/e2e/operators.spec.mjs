import { test, expect } from "./fixtures.mjs"
import assert from "node:assert/strict"
import { explorer } from "./explorer.mjs"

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
  test(`${route} 选择算子 ${id}`, async ({ page }) => {
    const { el } = explorer(page)
    const phase = id === "cache" ? "&phase=prefill" : ""
    await page.goto("#/dsv41/" + route + "?op=root" + phase)
    const op = el(`.flowNode[data-op="${id}"]`)
    await expect(op).toBeVisible()
    await op.click()
    await expect(el(`.flowNode[data-op="${id}"][aria-pressed=true]`)).toBeVisible()
    await expect(el(".ports h2")).toHaveText(await op.getAttribute("aria-label"), { useInnerText: true })
    if (id === "confidence") await expect(el(".ports")).toContainText(/Concat/, { useInnerText: true })
    if (id === "cache") await expect(el('[data-op="kv-rope"]')).toBeVisible()
    await page.keyboard.press("Escape")
    await expect(el(".operatorDialog")).not.toBeAttached()
  })
}

test("Qwen 路由专家加权求和", async ({ page }) => {
  const { click, verify } = explorer(page)
  await page.goto("#/qwen4-moe/layer/34/ffn?op=aggregate")
  await verify(".ports h2", "Weighted sum")
  await verify(".repeatGroup", "Routed expert")
  await verify(".ports", "路由专家输出")
  await click(".ports button:nth-child(2)")
  await verify(".ports h2", "Down projection")
  await verify(".ports", "专家组输出维度")
})

test("DSpark 阶段提示与 Indexer 端口", async ({ page }) => {
  const { el, verify, checkFeedback } = explorer(page)
  await page.goto("#/dsv41/dspark/2/head")
  await el(".phase").getByRole("button", { name: "Prefill", exact: true }).click()
  await verify(".toast", "仅在 Decode")
  await checkFeedback(".phase")
  await verify(".crumbs", "SWA")
  await page.goto("#/dsv41/layer/24/attn?op=root")
  await el("[data-op=index-score]").press("Enter")
  await verify(".ports h2", "Indexer score")
  await verify(".ports", "Head weights")
})

test("LatentMoE 上下投影符号", async ({ page }) => {
  const { el } = explorer(page)
  await page.goto("#/kimi-k31-pro/layer/27/ffn?op=latent-in")
  for (const [id, tex] of Object.entries({ "latent-in": "Pd", "latent-out": "Pu", up: "Wu", down: "Wd" })) {
    await expect(el(`[data-op="${id}"] math`).first()).toHaveText(tex)
  }
})

test("模块权重与实现", async ({ page, settle }) => {
  const { el, verify } = explorer(page)
  await page.goto("#/qwen3-8b/layer/0/mix")
  await verify(".moduleCard b", "RMSNorm")
  await verify(".crumbs", "RMSNorm")
  await page.goto("#/glm54/layer/26/attn?tab=1")
  await verify(".reading", "26, 54")
  await page.goto("#/kimi-k31-pro/layer/0/ffn")
  await expect(el(".inlineWeights math").last()).toBeVisible()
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
  await expect(el(".fusion .boundary")).toHaveCount(0)
  await expect(el(".reading")).not.toContainText(/上方实现|尚未建立可判定/, { useInnerText: true })
})

test("旧融合链接、跨层边界与框架源码", async ({ page }) => {
  const { el, click, verify } = explorer(page)
  await page.goto("#/dsv41/layer/14/read?view=fusion&target=a3&cube=no&device=A3")
  await expect(page).toHaveURL(/#\/dsv41\/layer\/14\/read\?tab=2$/)
  await verify(".fusion .boundary", "不可融合")
  await click(".openGraph")
  await verify(".implementation", "Engram")
  await expect(el(".mapped")).toHaveCount(0)
  await page.keyboard.press("Escape")
  await page.goto("#/dsv41/layer/14/ffn?tab=2")
  await verify(".fusion", "专家直写")
  await expect(el(".fusion .boundary")).toHaveCount(2)
  await expect(el(".fusion")).not.toContainText(/待判断|未知|L13 FFN/, { useInnerText: true })
  await page.goto("#/glm54/layer/26/attn?tab=2")
  await verify(".links", "SGLang · 技术说明")
  await verify(".links", "SGLang · PR 源码")
  const glmSource = await el(".links a[href*='/sgl-project/sglang/blob/']").first().getAttribute("href")
  assert.match(glmSource, /\/sgl-project\/sglang\/blob\/[0-9a-f]{40}\/.*\.py#L\d+/)
  await page.goto("#/qwen35-27b/layer/0/attn?tab=2")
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
})
