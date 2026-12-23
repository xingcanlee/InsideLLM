import { readFileSync } from "node:fs"
import { defineConfig } from "vite"
import solid from "@solidjs/vite-plugin"
import tailwindcss from "@tailwindcss/vite"

// Keep both SIL notices with the static site.
const fontNotices = ["inter", "jetbrains-mono"]
  .map((family) =>
    readFileSync(new URL(import.meta.resolve(`@fontsource-variable/${family}/LICENSE`)), "utf8"),
  )
  .join("\n")

export default defineConfig({
  root: "src",
  base: "./",
  plugins: [
    tailwindcss(),
    solid(),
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
  build: {
    outDir: "../dist",
    emptyOutDir: true,
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: "math", test: /node_modules[\\/]temml[\\/]/, priority: 20 },
            { name: "vendor", test: /node_modules[\\/]/, priority: 10 },
          ],
        },
      },
    },
  },
})
