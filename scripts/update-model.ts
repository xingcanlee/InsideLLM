import { readFile, readdir } from "node:fs/promises"
import { join } from "node:path"
import { parseArgs } from "node:util"
import { download, sha256, writeAtomic } from "./download.ts"
import { compile } from "./models.ts"
import { revision } from "./schema.ts"
import { cachePath, configPath, manifest, manifestPath, parseSnapshot } from "./sources.ts"

const json = (data: unknown) => JSON.stringify(data, null, 2) + "\n"

async function latest(name: string) {
  const bytes = await download(`api/models/${name}/revision/main?expand=sha`)
  return revision.parse(JSON.parse(bytes.toString("utf8")).sha)
}

type Update = { root?: string; rev?: string; dryRun?: boolean }

export async function updateModel(id: string, { root = ".", rev, dryRun }: Update = {}) {
  const file = join(root, manifestPath)
  const sources = await manifest(file)
  const current = sources.find((s) => s.id === id)
  if (!current) throw Error("Unknown model ID: " + id)
  if (current.source === "archive") throw Error(id + " uses a local archive")
  const next = { ...current, rev: rev === undefined ? await latest(current.name) : revision.parse(rev) }
  const bytes = await download(configPath(next))
  // A change of bytes under the same commit must never become a new trusted pin.
  if (next.rev !== current.rev) next.sha256 = sha256(bytes)
  compile(parseSnapshot(next, bytes))
  const result = { id, from: current.rev, to: next.rev, sha256: next.sha256 }
  if (next.rev === current.rev) return result

  const docs = join(root, "docs")
  const pinsFile = join(docs, "sources.json")
  const pins = JSON.parse(await readFile(pinsFile, "utf8"))
  const baseline = pins.sources.model
  const url = "https://huggingface.co/" + current.name
  const changes = new Map<string, string>()
  const tracked = ["config.json"]
  // The reference model also pins the implementation cited by the architecture notes.
  if (baseline.url === url) {
    if (baseline.revision !== current.rev || baseline.sha256["config.json"] !== current.sha256)
      throw Error("Model source mismatch in docs/sources.json")
    baseline.revision = next.rev
    baseline.sha256["config.json"] = next.sha256
    for (const path of Object.keys(baseline.sha256)) {
      if (path === "config.json") continue
      const hash = sha256(await download(`${next.name}/resolve/${next.rev}/${path}`))
      if (hash !== baseline.sha256[path]) console.warn(`Review changed reference and line anchors: ${path}`)
      baseline.sha256[path] = hash
      tracked.push(path)
    }
    changes.set(pinsFile, json(pins))
  }
  for (const name of await readdir(docs)) {
    if (!name.endsWith(".md")) continue
    const path = join(docs, name)
    const original = await readFile(path, "utf8")
    let text = original
    for (const target of tracked) {
      const link = (hash: string) => `${url}/blob/${hash}/${target}`
      text = text.replaceAll(link(current.rev), link(next.rev))
    }
    if (text !== original) changes.set(path, text)
  }
  if (!dryRun) {
    await writeAtomic(join(root, cachePath(next)), bytes)
    for (const [path, content] of changes) await writeAtomic(path, content)
    Object.assign(current, next)
    await writeAtomic(file, json(sources))
  }
  return result
}

if (import.meta.main) {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: { rev: { type: "string" }, "dry-run": { type: "boolean" } },
  })
  if (positionals.length !== 1) throw Error("Usage: pnpm update:model <id> [--rev <commit>] [--dry-run]")
  const dryRun = values["dry-run"]
  const result = await updateModel(positionals[0], { rev: values.rev, dryRun })
  console.log(result.from === result.to ? "Unchanged" : dryRun ? "Preview" : "Updated", result)
}
