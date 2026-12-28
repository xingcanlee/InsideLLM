import { test as base, expect } from "@playwright/test"

export { expect }
export const test = base.extend({
  baseURL: process.env.APP_URL,
  page: async ({ page, context, baseURL }, use) => {
    const problems = []
    const origin = new URL(baseURL).origin
    const external = (url) => url.protocol.startsWith("http") && url.origin !== origin
    const fontStylesheet = (url) => url.origin === "https://fonts.googleapis.com" && url.pathname === "/css2"
    context.on("weberror", (event) => problems.push(event.error().stack || event.error().message))
    // Observe redirects too. Only the first request of a redirect chain is routed.
    context.on("request", (request) => {
      const url = new URL(request.url())
      if (external(url) && !fontStylesheet(url)) problems.push(url.href)
    })
    // Use installed CJK fonts, keeping the bundled Inter and JetBrains Mono requests intact.
    await context.route(external, (route) => {
      if (fontStylesheet(new URL(route.request().url())))
        return route.fulfill({ contentType: "text/css", body: "" })
      return route.abort()
    })
    await use(page)
    expect(problems, "Uncaught browser errors or unexpected external requests").toEqual([])
  },
  // Geometry checks sample the rendered SVG after fonts, ResizeObserver and D3 updates.
  settle: async ({ page }, use) => {
    const settle = async () =>
      page.evaluate(async () => {
        await document.fonts.ready
        await new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))),
        )
      })
    await use(settle)
  },
})
