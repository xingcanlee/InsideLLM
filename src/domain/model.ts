export type Attention = "SWA" | "CSA2" | "CSA" | "HCA" | "DSA" | "GQA" | "GDN"
export type Phase = "prefill" | "decode"
export type Layer = {
  index: number
  draft: boolean
  attention: Attention
  ratio: number
  kv: number | null
  selection: number | null
  candidates: number | null
  memory: number | null
  experts: number
  top: number
  shared: number
  intermediate: number
  hash: boolean
}
export type Model = {
  id: string
  name: string
  rev: string
  sha256: string
  dim: number
  heads: number
  kvHeads: number
  width: number
  context: number
  window: number
  streams: number
  iterations: number
  qRank: number
  kvRank: number
  rope: number
  vHead: number
  indexHeads: number
  indexWidth: number
  budget: number
  scale: number
  linear?: { keys: number; values: number; kWidth: number; vWidth: number; kernel: number }
  memory?: { heads: number; width: number; max: number }
  spark?: { targets: number[]; block: number; rank: number }
  candidate?: { source: number; size: number; blocks: number }
  layers: Layer[]
  draft: Layer[]
}

export const range = (n: number) => Array.from({ length: n }, (_, i) => i)
export const tracks = range(4)
export const pressed = (b: boolean) => (b ? "true" : "false")
export const label = (l: Layer) => (l.draft ? "DS" : "L") + l.index
export const dimension = (m: Model) => (m.streams === 1 ? String(m.dim) : `${m.streams} × ${m.dim}`)
export const nameOf = (m: Model) => m.name.split("/")[1]
export const hf = (m: Model) => `https://huggingface.co/${m.name}/blob/${m.rev}/`
export const windowStart = (q: number, win: number) => Math.max(0, q + 1 - win)
export const slots = (q: number, ratio: number) => (ratio > 0 ? Math.floor((q + 1) / ratio) : 0)

// Deterministic illustration only.
export function exampleExperts(l: Layer, q: number) {
  if (l.top > l.experts) throw Error("Expert budget exceeds pool")
  const ids: number[] = []
  let seed = (q + 1) * 101 + (l.hash ? 0 : l.index) * 17
  for (let i = 0; i < l.top; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    let id = (seed >>> 8) % l.experts
    while (ids.includes(id)) id = (id + 1) % l.experts
    ids.push(id)
  }
  return ids.sort((a, b) => a - b)
}

export function role(l: Layer) {
  if (l.draft) return "草稿阶段"
  if (l.attention === "CSA2") {
    if (l.index === l.kv) return "生成 KV 与索引"
    if (l.index === l.selection) return "重选索引"
    return "复用 KV 与索引"
  }
  return l.hash ? "哈希路由" : l.experts ? "专家层" : "稠密层"
}
