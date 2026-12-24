export type Attention = "SWA" | "CSA2" | "CSA" | "HCA" | "MLA" | "DSA" | "GQA" | "GDN" | "KDA" | "QSA" | "MSA"
export type Phase = "prefill" | "decode"
export type Layer = {
  index: number
  draft: boolean
  attention: Attention
  ratio: number
  kv: number | null
  selection: number | null
  candidates: number | null
  ple?: boolean
  memory: number | null
  experts: number
  top: number
  shared: number
  intermediate: number
  hash: boolean
}
export type IndexPool = { size: number; groups: number }
export type Model = {
  id: string
  modelType: string
  name: string
  rev?: string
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
  qkNorm?: "layer" | "head" | "none"
  qkvBias?: boolean
  router?: "sigmoid" | "softmax"
  blockSize?: number
  gated?: {
    rank: number
    indexKV: number
    pleWidth: number
    kernel: number
    heads: number
    max: number
    vocab: number
  }
  swigluOai?: { limit: number; alpha: number }
  loop?: { start: number; length: number; cycles: number; window: number }
  kimi?: {
    block: number
    latent: number
    beta: number
    upBeta: number
    gateFloor: number
    extraKey: number
    indexNorm?: "layernorm" | "rmsnorm"
  }
  hy4?: {
    eps: number
    limit: number
    flash?: { pool: IndexPool; swaHeads: number; latent: number }
  }
  implementation?: string
  flash?: { groups: number; rank: number; limit: number; score: string }
  checkpoint?: {
    imageId: number
    visionLayers: number
    format: string
    scale: string
    block: number[]
    expert: string
  }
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
export const dimension = (m: Model) => (m.streams === 1 ? String(m.dim) : `${m.streams} \\times ${m.dim}`)
export const nameOf = (m: Model) => m.name.split("/")[1]
export const hf = (m: Model) => (m.rev ? `https://huggingface.co/${m.name}/blob/${m.rev}/` : null)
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
  return l.hash ? "哈希路由" : l.experts ? "专家层" : "稠密层"
}

export const inLoop = (m: Model, l: Layer) =>
  !!m.loop && l.index >= m.loop.start && l.index < m.loop.start + m.loop.length
export const latentWidth = (m: Model) => m.kimi?.latent ?? m.hy4?.flash?.latent
export const attentionHeads = (m: Model, l: Layer) =>
  l.attention === "SWA" && m.hy4?.flash ? m.hy4.flash.swaHeads : m.heads
export const expertWidth = (m: Model, l: Layer) => (l.experts ? (latentWidth(m) ?? m.dim) : m.dim)
export const moeName = (m: Model) => (latentWidth(m) ? "LatentMoE" : "MoE")
export const denseName = (m: Model) => (m.kimi ? "SiTU-GLU" : "SwiGLU")
export const gatedShared = (m: Model) => !!m.linear && !m.kimi
export const residualName = (m: Model) =>
  m.hy4 ? "iHC" : m.kimi ? "AttnRes" : m.gated ? "Gated residual" : m.streams > 1 ? "mHC" : "Residual"

// At a block boundary attention reads the old prefix, then archives it before the FFN reads.
export function attnRes(m: Model, l: Layer, ffn: boolean) {
  if (!m.kimi) return { boundary: false, blocks: 0 }
  const size = m.kimi.block
  return {
    boundary: !ffn && l.index % size === 0,
    blocks: ffn ? Math.floor(l.index / size) + 1 : Math.ceil(l.index / size),
  }
}
