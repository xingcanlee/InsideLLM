import { parseComparison, compareHref } from "../src/domain/compareRoute.ts"
import { compile } from "./models.ts"
import { parseFocus } from "../src/domain/regions.ts"
import { loadFacts } from "./sources.ts"
import assert from "node:assert/strict"
import { access, readFile, readdir } from "node:fs/promises"
import { dirname, resolve } from "node:path"

const files = [
  "README.md",
  ...(await readdir("docs")).filter((file) => file.endsWith(".md")).map((file) => "docs/" + file),
]
const { sources, examples, version } = JSON.parse(await readFile("docs/sources.json", "utf8"))
assert.equal(version, 1)
for (const key of ["model", "vllm", "ascend"]) {
  assert.match(sources[key].revision, /^[a-f0-9]{40}$/)
  assert.equal(new URL(sources[key].url).protocol, "https:")
}
for (const file of ["config.json", "inference/model.py"]) {
  assert.match(sources.model.sha256[file], /^[a-f0-9]{64}$/)
}

const facts = await loadFacts()
const models = facts.map(compile)
let count = 0
for (const file of files) {
  const md = await readFile(file, "utf8")
  for (const [, href] of md.matchAll(/\]\(([^)]+)\)/g)) {
    if (
      href.startsWith("http://127.0.0.1:5173/") ||
      href.startsWith("https://xingcanlee.github.io/InsideLLM/")
    ) {
      const { hash } = new URL(href)
      if (hash) {
        const [path, query] = hash.split("?")
        const [, id, kind, index] = path.split("/")
        if (id === "compare") {
          assert.equal(compareHref(parseComparison(models, new URLSearchParams(query))), hash, href)
          count++
          continue
        }
        const model = facts.find((f) => f.id === id)
        assert(model, href)
        const focus = new URLSearchParams(query).get("focus")
        if (focus !== null) assert(kind === undefined && parseFocus(compile(model), focus) !== null, href)
        if (kind !== undefined) {
          assert(kind === "layer" || kind === "dspark", href)
          const { config } = model
          const limit = kind === "dspark" ? config.num_nextn_predict_layers : config.num_hidden_layers
          assert(/^\d+$/.test(index) && Number(index) < limit, href)
        }
      }
    } else if (href.startsWith("https://")) {
      for (const source of Object.values(sources)) {
        const prefix = source.url + "/blob/"
        if (href.startsWith(prefix)) assert(href.startsWith(prefix + source.revision + "/"), href)
      }
    } else {
      await access(resolve(dirname(file), href.split("#")[0]))
    }
    count++
  }
}

const engram = new Set([1, 14])
assert(examples.layers.length && examples.megaMhc.length)
for (const { layer, kv, index, filtered, engram: hasEngram } of examples.layers) {
  assert(Number.isInteger(layer) && layer >= 0 && layer < 40)
  assert.equal(hasEngram, engram.has(layer))
  for (const id of [kv, index]) {
    assert(layer < 2 ? id === null : Number.isInteger(id) && id >= 2 && id <= layer)
  }
  assert.equal(filtered, index !== null && index > 20)
}
for (const { from, to, guards, expected } of examples.megaMhc) {
  assert([from, to].every((i) => Number.isInteger(i) && i >= 0 && i < 40))
  assert(to === from || to === from + 1)
  assert(["pass", "fail", "unknown"].includes(guards))
  const blocked = (from !== to && engram.has(to)) || guards === "fail"
  assert.equal(expected, blocked ? "blocked" : guards === "pass" ? "eligible" : "unknown")
}
console.log(files.length, "documents,", count, "references, source pins and examples OK")
