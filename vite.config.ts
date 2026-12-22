import { defineConfig } from "vite"
import solid from "@solidjs/vite-plugin"
import tailwindcss from "@tailwindcss/vite"

export default defineConfig({
  root: "prototype",
  base: "./",
  plugins: [solid(), tailwindcss()],
  build: { outDir: "../dist", emptyOutDir: true, modulePreload: false },
})
