import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { sha256, writeAtomic } from "../scripts/download"
import { sourceSchema } from "../scripts/schema"
import { cachePath, loadSource } from "../scripts/sources"

const config = {
  model_type: "qwen3",
  num_hidden_layers: 2,
  hidden_size: 128,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  max_position_embeddings: 1024,
  head_dim: 32,
  intermediate_size: 256,
}
const content = JSON.stringify(config) + "\n"
const source = {
  id: "example",
  name: "demo/example",
  rev: "a".repeat(40),
  sha256: sha256(Buffer.from(content)),
  modelType: config.model_type,
}
const request = vi.fn<typeof fetch>()
let root: string
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "llminside-"))
  vi.stubEnv("HF_ENDPOINT", "https://mirror.example/hub/")
  vi.stubEnv("HF_TOKEN", "test-token")
  vi.stubGlobal(
    "fetch",
    request.mockReset().mockImplementation(async () => new Response(content)),
  )
})
afterEach(async () => {
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
  await rm(root, { recursive: true, force: true })
})

it("fetches a pin once, repairs corrupt bytes and never sends hub credentials to mirrors", async () => {
  const path = join(root, cachePath(source))
  const fact = await loadSource(source, { root })
  expect(fact.config).toEqual(config)
  expect(await loadSource(source, { root })).toEqual(fact)
  expect(request).toHaveBeenCalledTimes(1)
  const [url, options] = request.mock.calls[0]
  expect(String(url)).toBe(`https://mirror.example/hub/demo/example/resolve/${source.rev}/config.json`)
  expect(options?.headers).toBeUndefined()
  await writeFile(path, content.trim())
  await loadSource(source, { root })
  expect(request).toHaveBeenCalledTimes(2)
  expect(await readFile(path, "utf8")).toBe(content)
})

it("verifies against the remote bytes without trusting or replacing a good cache", async () => {
  await loadSource(source, { root })
  request.mockResolvedValueOnce(new Response(content.trim()))
  await expect(loadSource(source, { root, verify: true })).rejects.toThrow(/SHA-256/)
  expect(await readFile(join(root, cachePath(source)), "utf8")).toBe(content)
})

it("does not cache a failed download or drift to main", async () => {
  request.mockResolvedValueOnce(new Response(null, { status: 404 }))
  await expect(loadSource(source, { root })).rejects.toThrow(/HTTP 404/)
  expect(request).toHaveBeenCalledTimes(1)
  request.mockResolvedValueOnce(new Response("{}"))
  await expect(loadSource(source, { root })).rejects.toThrow(/SHA-256/)
  await expect(readFile(join(root, cachePath(source)))).rejects.toMatchObject({ code: "ENOENT" })
})

it("retries transient errors and authenticates only to the hub", async () => {
  vi.stubEnv("HF_ENDPOINT", undefined)
  request.mockResolvedValueOnce(new Response(null, { status: 429, headers: { "retry-after": "0.01" } }))
  await loadSource(source, { root })
  expect(request).toHaveBeenCalledTimes(2)
  expect(request.mock.calls[1][1]?.headers).toEqual({ Authorization: "Bearer test-token" })
})

it("verifies local archives without network or build metadata in the model", async () => {
  const entry = { ...source, source: "archive", rev: undefined, family: "demo" }
  const archive = sourceSchema.parse(entry)
  expect(sourceSchema.safeParse({ ...entry, family: "../escape" }).success).toBe(false)
  expect(sourceSchema.safeParse({ ...source, rev: "main" }).success).toBe(false)
  const path = join(root, "models/archive/demo/example.json")
  await writeAtomic(path, content)
  const fact = await loadSource(archive, { root, verify: true })
  expect(fact).not.toHaveProperty("family")
  expect(fact).not.toHaveProperty("source")
  await writeFile(path, "{}")
  await expect(loadSource(archive, { root })).rejects.toThrow(/SHA-256/)
  expect(request).not.toHaveBeenCalled()
})
