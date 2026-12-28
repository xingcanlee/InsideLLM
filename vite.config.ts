import { readFileSync } from "node:fs"
import { dirname, posix, relative } from "node:path"
import { fileURLToPath } from "node:url"
import { defineConfig, normalizePath } from "vite"
import solid from "@solidjs/vite-plugin"
import tailwindcss from "@tailwindcss/vite"

// Keep both SIL notices with the static site.
const localFonts = ["inter", "jetbrains-mono"]
const fontNotices = localFonts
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
      name: "preload-local-fonts",
      transformIndexHtml: {
        order: "pre",
        handler(_, { server, filename }) {
          return localFonts.map((family) => {
            const file = `@fontsource-variable/${family}/files/${family}-latin-wght-normal.woff2`
            // Match Vite's CSS URL in dev and let the build fingerprint the same asset.
            const path = fileURLToPath(import.meta.resolve(file))
            const url = server
              ? posix.join("/@fs/", normalizePath(path))
              : normalizePath(relative(dirname(filename), path))
            return {
              tag: "link",
              attrs: {
                rel: "preload",
                as: "font",
                type: "font/woff2",
                crossorigin: true,
                href: url + "?no-inline",
              },
            }
          })
        },
      },
    },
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
