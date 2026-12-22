import { readFileSync } from "node:fs"
import { defineConfig } from "vite"
import solid from "@solidjs/vite-plugin"
import tailwindcss from "@tailwindcss/vite"

// Keep both SIL notices with the embedded font files in every HTML build.
const fontNotices = ["inter", "jetbrains-mono"]
  .map((family) =>
    readFileSync(new URL(import.meta.resolve(`@fontsource-variable/${family}/LICENSE`)), "utf8"),
  )
  .join("\n")

export default defineConfig({
  root: "src",
  base: "./",
  plugins: [
    solid(),
    tailwindcss(),
    {
      name: "font-notices",
      transformIndexHtml(html) {
        return html.replace(
          "</body>",
          () => `<script type="text/plain" id="font-licenses">\n${fontNotices}\n</script>\n</body>`,
        )
      },
    },
  ],
  build: { outDir: "../dist", emptyOutDir: true, modulePreload: false },
})
