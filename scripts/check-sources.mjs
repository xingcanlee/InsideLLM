import { readFile } from "node:fs/promises"
import { createHash } from "node:crypto"
import { deepStrictEqual, equal } from "node:assert/strict"

const models = JSON.parse(await readFile("models/facts.json", "utf8"))
for (const { id, name, rev, config, sha256 } of models) {
  const endpoint = "https://huggingface.co/" + name + "/resolve/" + rev + "/config.json"
  const response = await fetch(endpoint, { signal: AbortSignal.timeout(30000) })
  if (!response.ok) throw Error(id + " HTTP " + response.status)
  const bytes = Buffer.from(await response.arrayBuffer())
  equal(createHash("sha256").update(bytes).digest("hex"), sha256, id + " source differs")
  const raw = JSON.parse(bytes.toString("utf8"))
  for (const [key, value] of Object.entries(config)) {
    deepStrictEqual((raw.text_config ?? raw)[key], value, id + " " + key)
  }
  console.log(id, rev, Object.keys(config).length, "fields match")
}
