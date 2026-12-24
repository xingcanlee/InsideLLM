import { readFile } from "node:fs/promises"
import { join } from "node:path"
import { Readable } from "node:stream"
import { download, sha256, writeAtomic } from "./download.ts"
import { sourceSchema, schema, type Source } from "./schema.ts"

export const manifestPath = "models/index.json"

export async function manifest(file = manifestPath) {
  const sources = sourceSchema
    .array()
    .nonempty()
    .parse(JSON.parse(await readFile(file, "utf8")))
  if (new Set(sources.map((s) => s.id)).size !== sources.length) throw Error("Duplicate model profile")
  return sources
}

export function parseSnapshot(source: Source, bytes: Buffer) {
  if (sha256(bytes) !== source.sha256) throw Error(source.id + " · config.json SHA-256 mismatch")
  return parseConfig(source, bytes)
}

function parseConfig(source: Source, bytes: Buffer) {
  const raw = JSON.parse(bytes.toString("utf8"))
  return schema.parse({
    ...source,
    metadata: raw,
    checkpoint: source.modelType === "deepseek_v41_text" ? raw : undefined,
    config: raw.text_config ? { model_type: raw.model_type, ...raw.text_config } : raw,
  })
}

type HubSource = Exclude<Source, { source: "archive" }>
export const configPath = ({ name, rev }: HubSource) => `${name}/resolve/${rev}/config.json`
export const cachePath = ({ id, rev }: HubSource) => `.cache/models/${id}-${rev}.json`

export async function loadSource(source: Source, { root = ".", verify = false } = {}) {
  if (source.source === "archive") {
    const file = join(root, "models/archive", source.family, source.id + ".json")
    return parseSnapshot(source, await readFile(file))
  }
  const file = join(root, cachePath(source))
  if (!verify) {
    const cached = await readFile(file).catch((e) => {
      if (e.code !== "ENOENT") throw e
    })
    if (cached && sha256(cached) === source.sha256) return parseConfig(source, cached)
  }
  const bytes = await download(configPath(source))
  const fact = parseSnapshot(source, bytes)
  if (!verify) await writeAtomic(file, bytes)
  return fact
}

export async function loadFacts(sources?: Source[], options: { verify?: boolean } = {}) {
  // Preserve manifest order even when requests finish out of order.
  const facts: ReturnType<typeof parseSnapshot>[] = []
  const stream = Readable.from(sources ?? (await manifest())).map((s: Source) => loadSource(s, options), {
    concurrency: 6,
  })
  for await (const fact of stream) facts.push(fact)
  return facts
}
