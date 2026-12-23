import { readFile } from "node:fs/promises"
import { createHash } from "node:crypto"
import { sourceSchema, schema, type Source } from "./schema.ts"

export const snapshotPath = (source: Source) => `models/${source.id}/config.json`
export async function manifest() {
  const sources = sourceSchema
    .array()
    .nonempty()
    .parse(JSON.parse(await readFile("models/index.json", "utf8")))
  if (new Set(sources.map((s) => s.id)).size !== sources.length) throw Error("Duplicate model profile")
  return sources
}
export function parseSnapshot(source: Source, bytes: Buffer) {
  if (createHash("sha256").update(bytes).digest("hex") !== source.sha256)
    throw Error(source.id + " · config.json SHA-256 mismatch")
  const raw = JSON.parse(bytes.toString("utf8"))
  return schema.parse({
    ...source,
    checkpoint: source.modelType === "deepseek_v41_text" ? raw : undefined,
    config: raw.text_config ? { model_type: raw.model_type, ...raw.text_config } : raw,
  })
}
export async function loadFacts() {
  const sources = await manifest()
  return Promise.all(
    sources.map(async (source) => parseSnapshot(source, await readFile(snapshotPath(source)))),
  )
}
