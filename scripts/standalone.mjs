// Package both views for local file:// viewing.
import { readFile, writeFile } from "node:fs/promises"
const read = (path) => readFile(new URL("../dist/" + path, import.meta.url), "utf8")
let html = await read("index.html")
for (const tag of html.matchAll(/<script [^>]*src="([^"]+)"><\/script>|<link [^>]*href="([^"]+)">/g)) {
  const content = await read(tag[1] || tag[2])
  html = html.replace(tag[0], () =>
    tag[1]
      ? '<script type="module">' + content.replaceAll("</script", "<\\/script") + "</script>"
      : "<style>" + content + "</style>",
  )
}
await writeFile(new URL("../dist/mhc.html", import.meta.url), html)
await writeFile(new URL("../dist/layer14.html", import.meta.url), html)
await writeFile(new URL("../dist/LLMInside.html", import.meta.url), html)
