import { chromium } from "@playwright/test"
import assert from "node:assert/strict"

const browser = await chromium.launch({channel: process.env.CHROME_CHANNEL || undefined})
try {
  const page = await browser.newPage({viewport:{width:1280,height:780}})
  const errors = []
  page.on("pageerror", error => errors.push(error.message))
  page.on("request", request => {
    if (request.url().startsWith("http")) errors.push(request.url())
  })
  page.setDefaultTimeout(3000)
  const load = name => page.goto(new URL("../dist/" + name + ".html",import.meta.url).href)
  const click = selector => page.locator(selector).first().click()
  const detail = () => page.locator(".reading").innerText()
  await page.clock.install()
  await load("layer14")
  const fonts = await page.evaluate(async () => {
    await document.fonts.ready
    return Array.from(document.fonts).filter(font => font.status === "loaded").map(font => font.family)
  })
  assert(fonts.includes("Inter") && fonts.includes("JetBrains Mono"))
  assert.match(await page.locator("#font-licenses").textContent(), /SIL Open Font License/)
  assert.equal(await page.locator(".experts button").count(),384)
  assert.equal(await page.locator(".experts .routed").count(),6)
  await click(".hashBank button:last-child")
  assert.match(await detail(),/16–23/)
  await click(".mask input")
  assert.match(await detail(),/gate = 0/)
  await click(".comb button:nth-child(2)")
  assert.match(await detail(),/写回/)
  await click(".attMaps button:last-child")
  assert.match(await detail(),/2046/)
  await click(".samples button:last-child")
  assert.match(await detail(),/2047/)
  await click(".experts button:nth-child(63)")
  assert.match(await detail(),/示例选中/)
  await click(".pool button[aria-label=共享专家]")
  assert.match(await detail(),/始终参与/)
  await click("nav button:nth-child(2)")
  assert.match(await detail(),/down_proj/)
  await click("nav button:nth-child(3)")
  assert.match(await detail(),/已阻断/)
  await click(".controls button:first-child")
  await click(".play")
  for(let i=1;i<=6;i++){
    await page.clock.runFor(2200)
    assert.equal(await page.locator(`.r${i} button`).getAttribute("aria-pressed"),"true")
  }
  assert.equal(await page.locator(".play").innerText(),"逐步演示")
  for (const width of [1440,1024,768,390,320]){
    await page.setViewportSize({width,height:800})
    assert(await page.evaluate(()=>document.body.scrollWidth<=innerWidth))
  }
  await click(".r2 .node")
  assert(await page.locator(".inspector").isVisible())
  await click(".closeSheet")
  assert(!await page.locator(".inspector").isVisible())
  await load("mhc")
  await click(".switch button")
  assert.match(await page.locator(".equation").innerText(),/comb\[i, 0\]/)
  assert.deepEqual(errors,[])
  console.log("Offline interaction checks passed")
} finally {
  await browser.close()
}
