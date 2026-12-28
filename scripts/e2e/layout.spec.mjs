import { test, expect } from "./fixtures.mjs"
import assert from "node:assert/strict"

// Measure rendered targets: the zoom readout alone misses translations and row reflow.
function geometry(page, settle) {
  const el = (selector) => page.locator(selector)
  const go = async (route) => {
    await page.goto("#/" + route)
    await expect(el(".board .paper")).toBeAttached()
    await settle()
  }
  const click = async (selector) => {
    await el(selector).click()
    await settle()
  }
  const boxes = async (selector) => {
    const result = await el(selector).evaluateAll((nodes) =>
      nodes.map((node) => {
        // Firefox includes strokes and markers in client rects. Measure the same
        // geometry DiagramCanvas fits, transformed into viewport coordinates.
        if (node instanceof SVGRectElement || node instanceof SVGGElement) {
          const { x, y, width, height } = node.getBBox()
          const matrix = node.getScreenCTM()
          const origin = new DOMPoint(x, y).matrixTransform(matrix)
          return [origin.x, origin.y, width * matrix.a, height * matrix.d]
        }
        const { x, y, width, height } = node.getBoundingClientRect()
        return [x, y, width, height]
      }),
    )
    assert.ok(result.length && result.every((box) => box[2] && box[3]), selector)
    return result
  }
  const stable = async (selector, before) => {
    const after = await boxes(selector)
    assert.equal(after.length, before.length, selector)
    after.forEach((box, i) => {
      assert.ok(
        box.every((v, j) => Math.abs(v - before[i][j]) < 1),
        page.viewportSize().width + "px " + page.url() + " " + selector + " " + before[i] + " -> " + box,
      )
    })
  }
  const zoom = () => el(".board .zoomBar span").innerText()
  const checkFit = async (selector = ".board .paper", padding = 16, maxFit = 2.1) => {
    const [paper, drawing] = await boxes(selector + "," + selector + " > g")
    const { scale, fits } = await el(selector + " > g").evaluate((g) => {
      const frame = g.ownerSVGElement.getBoundingClientRect()
      const ink = g.getBoundingClientRect()
      return {
        scale: g.getScreenCTM().a,
        fits:
          ink.left >= frame.left &&
          ink.right <= frame.right &&
          ink.top >= frame.top &&
          ink.bottom <= frame.bottom,
      }
    })
    assert.ok(fits, page.url() + " drawing clipped by canvas")
    const room = Math.min(paper[2] - drawing[2], paper[3] - drawing[3])
    assert.ok(
      Math.abs(room - 2 * padding) < 1 || Math.abs(scale - maxFit) < 0.001,
      page.url() + " unused space " + room,
    )
    for (const axis of [0, 1]) {
      const start = drawing[axis] - paper[axis]
      const end = paper[axis + 2] - drawing[axis + 2] - start
      assert.ok(
        Math.min(start, end) >= 0 && Math.abs(start - end) < 1,
        page.url() + " axis " + axis + " margins " + [start, end],
      )
    }
  }
  const checkEdges = async () => {
    const [bar, ...cards] = await boxes(".detail > div:first-child,.moduleCard,.equationPanel,.inspector")
    assert.ok(cards.length >= 3)
    for (const card of cards) {
      assert.ok(
        Math.abs(card[0] + card[2] - bar[0] - bar[2]) < 1,
        "detail edges " + page.url() + " " + card + " vs " + bar,
      )
    }
    assert.ok(await el(".moduleBody").evaluate((n) => n.scrollWidth <= n.clientWidth + 1))
  }
  return { el, go, click, boxes, stable, zoom, checkFit, checkEdges }
}

test("全景与推演的宽屏边界和全屏往返", async ({ page, settle }) => {
  const { el, go, click, boxes, stable } = geometry(page, settle)
  // An inactive fullscreen switch alone does not rule out an edge-to-edge canvas.
  await page.setViewportSize({ width: 1920, height: 960 })
  await go("dsv41")
  const normal = await boxes(".board")
  assert.ok(normal[0][0] > 0)
  for (const [route, frame] of [
    ["dsv41", ".board"],
    ["lab/dense", "[data-attention-lab] > section"],
  ]) {
    await page.goto("#/" + route)
    await expect(el(frame + " .paper")).toBeVisible()
    await settle()
    await stable(frame, normal)
    await expect(el("[data-fullscreen=true]")).toHaveCount(0)
    await click(frame + ' [aria-label="全屏查看"]')
    await stable("[data-fullscreen=true]", [[0, 0, 1920, 960]])
    await page.keyboard.press("Escape")
    await settle()
    await stable(frame, normal)
    await page.keyboard.press("f")
    await expect(el('[data-fullscreen=true] [aria-label="退出全屏"]')).toBeVisible()
    await click(frame + ' [aria-label="退出全屏"]')
    await stable(frame, normal)
  }
})

for (const width of [1280, 390]) {
  test(`${width}px 全景首帧、首页入口与 KV 分组`, async ({ page, settle }) => {
    const { el, go, boxes, checkFit } = geometry(page, settle)
    await page.setViewportSize({ width, height: 844 })
    const capture = await page.addInitScript(() => {
      window.readOverview = () => {
        const tile = document.querySelector("[data-layer=L14] .tileOutline")
        if (!tile) return
        const { x, y, width, height } = tile.getBoundingClientRect()
        return [document.querySelector(".zoomBar span").textContent, x, y, width, height]
      }
      requestAnimationFrame(function sample() {
        window.firstOverview = window.readOverview()
        if (!window.firstOverview) requestAnimationFrame(sample)
      })
    })
    await go("dsv41")
    await capture.dispose()
    const [first, settled] = await page.evaluate(() => [window.firstOverview, window.readOverview()])
    assert.ok(first, "missing first overview frame")
    assert.deepEqual(first, settled, "overview shifted after first frame at " + width)

    await page.goto("#/")
    const action = page.getByRole("button", { name: "进入模型全景" })
    const topics = page.getByRole("button", { name: "探索专题" })
    await expect(action).toBeVisible()
    await settle()
    const primary = await action.boundingBox()
    const secondary = await topics.boundingBox()
    assert.equal(primary.height, secondary.height)
    assert.equal(primary.width, secondary.width)
    if (width === 1280) assert.equal(primary.y, secondary.y)

    await page.goto("#/lab/heads")
    const lab = "[data-attention-lab] .paper"
    await expect(el(lab)).toBeVisible()
    await settle()
    await checkFit(lab, 14, 1.65)
    const steps = el('[aria-label="逐步搭建步骤"] button')
    await steps.first().click()
    await settle()
    await checkFit(lab, 14, 1.65)
    await steps.last().click()
    await settle()
    await checkFit(lab, 14, 1.65)
    await page.getByRole("button", { name: "头分组对比" }).click()
    await settle()
    await checkFit(lab, 16, 1.65)
    const controls = '[aria-label="切换 KV 头数对比"] button'
    for (const [x, , w] of await boxes(controls)) {
      assert.ok(x >= 0 && x + w <= width, "clipped grouping control")
    }
    assert.equal(await page.evaluate(() => window.scrollY), 0)

    // Reuse the same mounted diagram. A fresh visit cannot expose stale group geometry.
    for (const count of [8, 4, 1, 2, 8]) {
      await el(controls)
        .filter({ hasText: count + " KV" })
        .click()
      await settle()
      const groups = await el("[data-kv-group]").evaluateAll((nodes) =>
        nodes.map((node) => {
          const { x, width } = node.querySelector(":scope > rect").getBBox()
          const lines = Array.from(
            node.querySelectorAll("[data-query-head]"),
            (path) => path.getPointAtLength(path.getTotalLength()).x,
          )
          return { x, width, lines }
        }),
      )
      assert.equal(groups.length, count)
      for (const [i, group] of groups.entries()) {
        if (i) assert.ok(group.x > groups[i - 1].x + groups[i - 1].width, "overlapping KV blocks")
        assert.equal(group.lines.length, 8 / count)
        for (const x of group.lines)
          assert.ok(Math.abs(x - group.x - group.width / 2) < 1, "query misses KV center")
      }
    }
  })
}
for (const [width, height] of [
  [1440, 900],
  [1280, 800],
  [1024, 768],
  [768, 800],
  [701, 800],
  [390, 844],
  [320, 640],
]) {
  test(`${width}px 分区切换、层图缩放与详情对齐`, async ({ page, settle }) => {
    const { el, go, click, boxes, stable, zoom, checkFit, checkEdges } = geometry(page, settle)
    await page.setViewportSize({ width, height })
    for (const [id, choices] of [
      ["glm54", ["Coda", "Prelude", "Loop"]],
      ["kimi-k31-pro", ["B1", "B4", "B7", "B0"]],
    ]) {
      await go(id)
      const strip = "[data-region] .tileOutline"
      const initial = await boxes(strip)
      const scale = await zoom()
      for (const choice of choices) {
        const target = "[data-region=" + choice + "] .target"
        await click(target)
        await expect(el(target)).toHaveAttribute("aria-expanded", "true")
        const labels = await el("[data-region-view] text").allTextContents()
        assert.doesNotMatch(labels.join(" "), /单击预览|双击进入/)
        if (choice === "Loop") assert.ok(labels.some((label) => label.includes("层共享 Top-K")))
        if (choice === "B7") {
          const tile = el("[data-layer=L92] .target")
          assert.match(await tile.getAttribute("aria-description"), /双击进入层图/)
          await expect(page.getByRole("button", { name: "进入 L84 层图" })).toBeVisible()
        }
        assert.equal(await zoom(), scale)
        await stable(strip, initial)
      }
      await expect(el(".boardBar")).not.toContainText(/滚轮/, { useInnerText: true })
      assert.match(await el(".board .zoomBar").getAttribute("title"), /缩放/)
      const chrome = ".boardBar,.canvasViewport,.legend"
      const frame = await boxes(chrome)
      await click('button:text-is("全部层")')
      await stable(chrome, frame)
      await click('button:text-is("分区")')
      await stable(chrome, frame)
      await stable(strip, initial)
    }

    for (const suffix of width >= 701 ? ["", "/attn"] : [""]) {
      for (const route of [
        "dsv41/layer/0",
        "glm54/layer/25",
        "dsv41/dspark/0",
        "dsv41/dspark/1",
        "dsv41/dspark/2",
      ]) {
        await go(route + suffix)
        if (route === "dsv41/layer/0") {
          await expect(el(".board .paper")).not.toContainText(/本层未配置|路残差直通/)
        }
        if (suffix) await checkEdges()
        const checkEngram = route === "dsv41/layer/0"
        const target = checkEngram
          ? ".board .paper,[data-step=attn] .hotspot,[data-step=ffn] .hotspot"
          : ".board .paper,[data-step=attn] .hotspot"
        const before = await boxes(target)
        assert.equal(before.length, checkEngram ? 3 : 2)
        const inputPositions = () =>
          el(".board .paper > g").evaluate((g) => [
            g.querySelector(":scope > foreignObject").y.baseVal.value,
            ...Array.from(g.querySelectorAll(":scope > path.stream"), (path) => path.getPointAtLength(0).y),
          ])
        await checkFit()
        const compact = checkEngram ? await inputPositions() : null
        const scale = await zoom()
        const draft = route.includes("dspark")
        await click(draft ? ".phase button:first-child" : "[aria-label=下一层]")
        await checkFit()
        if (draft) {
          await expect(page).toHaveURL(/phase=prefill/)
          await expect(el("[data-step=ffn],[data-step=head]")).toHaveCount(0)
          await expect(el("[data-step=taps]")).toHaveCount(route.endsWith("/0") ? 1 : 0)
          await stable(".board .paper", [before[0]])
        } else if (route.startsWith("glm"))
          await expect(page.getByRole("button", { name: /Damp Gate.*查看循环/ })).toBeVisible()
        else {
          await expect(el("[data-step=memory]")).toBeVisible()
          assert.equal(compact.length, 5)
          assert.deepEqual(await inputPositions(), compact)
          // Engram changes the fitted scale. Both stages must still scale and move as a unit.
          const withMemory = await boxes(target)
          const ratio = withMemory[1][2] / before[1][2]
          const [x, y] = withMemory[1]
          await stable(
            target,
            before.map(([left, top, w, h], i) =>
              i
                ? [x + (left - before[1][0]) * ratio, y + (top - before[1][1]) * ratio, w * ratio, h * ratio]
                : before[0],
            ),
          )
          await click("[aria-label=下一层]")
          await checkFit()
          await stable(target, before)
          assert.deepEqual(await inputPositions(), compact)
          await click("[aria-label=上一层]")
          await stable(target, withMemory)
        }
        if (!checkEngram && !draft) await stable(target, before)
        await click(draft ? ".phase button:last-child" : "[aria-label=上一层]")
        assert.equal(await zoom(), scale)
        await checkFit()
        if (draft) await expect(el("[data-step=head]")).toHaveCount(route.endsWith("/2") ? 1 : 0)
        await stable(target, before)
        if (checkEngram) assert.deepEqual(await inputPositions(), compact)
      }
    }

    await go("kimi-k31-pro/layer/27/attn")
    await checkEdges()
    await go("dsv41")
    const legend = ".legend > div button,.legend > button"
    const items = await boxes(legend)
    for (const name of ["SWA", "Engram", "Engram"]) {
      await click(".legend [aria-label=" + name + "]")
      await stable(legend, items)
    }
    await click(".pickLayer")
    const dialog = await boxes(".pickerDialog,.pickerDialog input")
    const firstLayer = ".pickList section button[aria-pressed]"
    const pickerTop = (await boxes(firstLayer))[0][1]
    for (const filter of ["复用 KV", "全部"]) {
      await click('.filterList button:text-is("' + filter + '")')
      assert.equal((await boxes(firstLayer))[0][1], pickerTop)
    }
    for (const query of ["not-a-layer", ""]) {
      await el(".pickerDialog input").fill(query)
      await settle()
      await stable(".pickerDialog,.pickerDialog input", dialog)
    }
    await page.keyboard.press("Escape")
    await go("dsv41/layer/14/read")
    await checkEdges()
    if (width === 1440) {
      await el(".moduleBody").evaluate((node) => (node.scrollTop = 75))
      assert.equal(await el(".moduleBody").evaluate((node) => node.scrollTop), 75)
    }
    const tabs = await boxes(".inspector nav")
    for (const name of ["CSA2 post", "FFN pre", "FFN post", "CSA2 pre"]) {
      await click('.moduleCard button:text-is("' + name + '")')
      await stable(".inspector nav", tabs)
    }
    await go("dsv41/layer/14/attn?op=attn-score")
    const upstream = ".ports .mt-5 button"
    await expect(el(upstream).first()).toBeVisible()
    const top = (await el(upstream).first().boundingBox()).y
    for (const id of ["softmax", "qnorm", "attn-score"]) {
      await el("[data-op=" + id + "]").press("Enter")
      await settle()
      await expect(el("[data-op=" + id + "]")).toHaveAttribute("aria-pressed", "true")
      assert.ok(
        Math.abs((await el(upstream).first().boundingBox()).y - top) < 1,
        "upstream button " + id + " at " + width,
      )
    }
    await page.keyboard.press("Escape")
  })
}

test("全景和分区各自保留缩放", async ({ page, settle }) => {
  const { go, click, boxes, stable } = geometry(page, settle)
  await page.setViewportSize({ width: 1280, height: 800 })
  await go("glm54")
  await click('[aria-label="放大画布"]')
  const regions = await boxes("[data-region] .tileOutline")
  await click('button:text-is("全部层")')
  await click('[aria-label="缩小画布"]')
  const all = await boxes("[data-layer=L0] .tileOutline")
  await click('button:text-is("分区")')
  await stable("[data-region] .tileOutline", regions)
  await click('button:text-is("全部层")')
  await stable("[data-layer=L0] .tileOutline", all)
})

test("DSpark 阶段保留缩放和层间平移", async ({ page, settle }) => {
  const { el, go, click, boxes, stable, zoom, checkFit } = geometry(page, settle)
  await page.setViewportSize({ width: 1440, height: 900 })
  await go("dsv41/dspark/1")
  await click('[aria-label="放大画布"]')
  const decode = await boxes("[data-step=attn] .hotspot")
  await click(".phase button:first-child")
  await checkFit()
  await click("[aria-label=下一层]")
  await checkFit()
  await click(".phase button:last-child")
  await stable("[data-step=attn] .hotspot", decode)
  await click('[aria-label="适应画布"]')
  await checkFit()

  await go("dsv41/layer/0/attn")
  await el("[role=separator]").press("ArrowLeft")
  await settle()
  await click('[aria-label="放大画布"]')
  const unpanned = await boxes("[data-step=attn] .hotspot")
  const canvas = el(".board .paper")
  const box = await canvas.boundingBox()
  await page.mouse.move(box.x + 40, box.y + 80)
  await page.mouse.down()
  await page.mouse.move(box.x + 65, box.y + 100, { steps: 5 })
  await page.mouse.up()
  const before = await boxes("[data-step=attn] .hotspot")
  assert.ok(Math.abs(unpanned[0][0] - before[0][0]) > 10, "drag moved the drawing")
  const scale = await zoom()
  await click("[aria-label=下一层]")
  await expect(el("[role=separator]")).toHaveAttribute("aria-valuenow", "48")
  assert.equal(await zoom(), scale)
  await stable("[data-step=attn] .hotspot", before)
})
