import { mkdir, readFile, rename, writeFile, rm } from "node:fs/promises"
import { dirname } from "node:path"
import { manifest, parseSnapshot, snapshotPath } from "./sources.ts"
import { compile } from "./models.ts"

const args = process.argv.slice(2)
const sync = args[0] === "--sync"
if (sync) args.shift()
const sources = await manifest()
const selected = args.length ? sources.filter((s) => args.includes(s.id)) : sources
if (selected.length !== new Set(args).size && args.length)
  throw Error("Unknown model ID. Choose from " + sources.map((s) => s.id).join(", "))

const verified = await Promise.all(
  selected.map(async (source) => {
    const { id, name, rev } = source
    const endpoint = `https://huggingface.co/${name}/resolve/${rev}/config.json`
    const response = await fetch(endpoint, { signal: AbortSignal.timeout(30000) })
    if (!response.ok) throw Error(id + " HTTP " + response.status)
    const bytes = Buffer.from(await response.arrayBuffer())
    compile(parseSnapshot(source, bytes))
    return { source, bytes }
  }),
)
for (const { source, bytes } of verified) {
  const file = snapshotPath(source)
  const current = await readFile(file).catch((e) => {
    if (e.code !== "ENOENT") throw e
  })
  if (current?.equals(bytes)) {
    console.log(source.id, source.rev, "verified")
    continue
  }
  if (!sync) throw Error(`${file} differs. Run pnpm sync:models ${source.id}`)
  await mkdir(dirname(file), { recursive: true })
  const tmp = `${file}.${process.pid}.tmp`
  try {
    await writeFile(tmp, bytes, { flag: "wx" })
    await rename(tmp, file)
  } finally {
    await rm(tmp, { force: true })
  }
  console.log(source.id, source.rev, "updated")
}
