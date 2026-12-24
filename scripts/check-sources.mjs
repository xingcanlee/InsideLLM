import { loadFacts, manifest } from "./sources.ts"
import { compile } from "./models.ts"

const ids = new Set(process.argv.slice(2))
const sources = await manifest()
const selected = sources.filter((s) => !ids.size || ids.has(s.id))
if (ids.size && selected.length !== ids.size)
  throw Error("Unknown model ID. Choose from " + sources.map((s) => s.id).join(", "))

for (const fact of await loadFacts(selected, { verify: true })) {
  compile(fact)
  console.log(fact.id, fact.rev ?? "archive", "verified")
}
