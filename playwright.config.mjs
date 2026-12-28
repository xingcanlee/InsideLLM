import { defineConfig } from "@playwright/test"

const engine = process.env.ENGINE || "chromium"
if (!["chromium", "firefox", "webkit"].includes(engine))
  throw new Error("ENGINE must be chromium, firefox or webkit")

export default defineConfig({
  testDir: "./scripts/e2e",
  globalSetup: "./scripts/e2e/preview.mjs",
  fullyParallel: true,
  workers: process.env.CI ? 2 : 4,
  forbidOnly: !!process.env.CI,
  reporter: "list",
  use: {
    browserName: engine,
    channel: engine === "chromium" ? process.env.CHROME_CHANNEL || undefined : undefined,
    // Exercise the space consumed by classic scrollbars in headless Chromium.
    launchOptions: { ignoreDefaultArgs: engine === "chromium" ? ["--hide-scrollbars"] : undefined },
    viewport: { width: 1280, height: 800 },
    hasTouch: true,
    actionTimeout: 5000,
    navigationTimeout: 15000,
    screenshot: "only-on-failure",
    trace: { mode: "retain-on-failure", screenshots: false },
  },
})
