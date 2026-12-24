import { randomUUID, createHash } from "node:crypto"
import { mkdir, rename, rm, writeFile } from "node:fs/promises"
import { dirname } from "node:path"
import { setTimeout as sleep } from "node:timers/promises"

export const sha256 = (bytes: Buffer) => createHash("sha256").update(bytes).digest("hex")

export async function writeAtomic(file: string, data: Buffer | string) {
  await mkdir(dirname(file), { recursive: true })
  const tmp = `${file}.${randomUUID()}.tmp`
  try {
    await writeFile(tmp, data, { flag: "wx" })
    await rename(tmp, file)
  } finally {
    await rm(tmp, { force: true })
  }
}

const hub = "https://huggingface.co"
const attempts = 3

export async function download(path: string): Promise<Buffer> {
  const url = new URL(path, (process.env.HF_ENDPOINT || hub).replace(/\/+$/, "") + "/")
  const token = process.env.HF_TOKEN
  const headers = token && url.origin === hub ? { Authorization: `Bearer ${token}` } : undefined
  for (let attempt = 1; ; attempt++) {
    let delay = 500 * 2 ** (attempt - 1)
    try {
      const response = await fetch(url, { headers, signal: AbortSignal.timeout(30_000) })
      if (response.ok) return Buffer.from(await response.arrayBuffer())
      await response.body?.cancel()
      const retry = Number(response.headers.get("retry-after"))
      if ((response.status !== 429 && response.status < 500) || attempt === attempts || retry > 60) {
        throw new Error(`HTTP ${response.status}`)
      }
      if (retry > 0) delay = retry * 1000
    } catch (error) {
      const transient =
        error instanceof TypeError || (error instanceof Error && error.name === "TimeoutError")
      if (!transient || attempt === attempts) throw new Error(`${path} · ${error}`, { cause: error })
    }
    await sleep(delay)
  }
}
