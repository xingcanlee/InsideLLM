export const defaultPosition = 4094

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
type SpecFields = {
  vocab?: number
  quantization?: string
  expertQuantization?: string
  scale?: string
  visionLayers?: number
  mtp?: number
  mtpModules?: number
  mrope?: boolean
  tied?: boolean
  outputRank?: number
  outputGroups?: number
}
export type ModelSpec = SpecFields & {
  sources: Partial<Record<keyof SpecFields | "context" | "dim" | "layers", string>>
}
export type Model = {
  spec: ModelSpec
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
  router?: "sigmoid" | "softmax" | "sqrtsoftplus"
  routerGroups?: { count: number; keep: number }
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
  ffn?: {
    latent?: { width: number; preUpNorm: boolean }
    situ?: { beta: number; upBeta: number }
    gatedShared?: boolean
    routedLimit?: number
    expertLimit?: number
    postNorm?: boolean
  }
  kimi?: {
    block: number
    gateFloor: number
    extraKey: number
    indexNorm?: "layernorm" | "rmsnorm"
  }
  hy4?: {
    eps: number
    flash?: { pool: IndexPool; swaHeads: number }
  }
  flash?: { decoderStart: number; groups: number; rank: number; limit: number; score: string }
  checkpoint?: {
    imageId: number
    visionLayers: number
    format: string
    scale: string
    block: number[]
    expert: string
  }
  linear?: {
    keys: number
    values: number
    kWidth: number
    vWidth: number
    kernel: number
    outputGate?: "sigmoid" | "silu"
    betaScale?: number
  }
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
export function usesQwen3GemmaNorm(m: Model) {
  return m.modelType === "qwen3_next" || m.modelType === "qwen3_5_text" || m.modelType === "qwen3_5_moe_text"
}

export function usesOffsetNorm(m: Model) {
  return !!m.swigluOai || !!m.gated || usesQwen3GemmaNorm(m)
}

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
  if (l.draft) return "Draft 阶段"
  return l.hash ? "哈希路由" : l.experts ? "专家层" : "稠密层"
}

export const inLoop = (m: Model, l: Layer) =>
  !!m.loop && l.index >= m.loop.start && l.index < m.loop.start + m.loop.length
export const latentWidth = (m: Model) => m.ffn?.latent?.width
export const attentionHeads = (m: Model, l: Layer) =>
  l.attention === "SWA" && m.hy4?.flash ? m.hy4.flash.swaHeads : m.heads
export const expertWidth = (m: Model, l: Layer) => (l.experts ? (latentWidth(m) ?? m.dim) : m.dim)
export const moeName = (m: Model) => (latentWidth(m) ? "LatentMoE" : "MoE")
export const denseName = (m: Model) => (m.ffn?.situ ? "SiTU-GLU" : "SwiGLU")
export const gatedShared = (m: Model) => !!m.ffn?.gatedShared

export function residualPlan(m: Model) {
  if (m.hy4) return { kind: "iHC", eps: m.hy4.eps, coefficients: 2 * m.streams } as const
  if (m.kimi) return { kind: "AttnRes", block: m.kimi.block } as const
  if (m.gated) return { kind: "Gated residual", rank: m.gated.rank } as const
  if (m.streams > 1)
    return { kind: "mHC", coefficients: m.streams * (m.streams + 2), delayed: !!m.flash } as const
  return { kind: "Residual" } as const
}
export const residualName = (m: Model) => residualPlan(m).kind

// At a block boundary attention reads the old prefix, then archives it before the FFN reads.
export function attnRes(m: Model, l: Layer, ffn: boolean) {
  const plan = residualPlan(m)
  if (plan.kind !== "AttnRes") return { boundary: false, blocks: 0 }
  const size = plan.block
  return {
    boundary: !ffn && l.index % size === 0,
    blocks: ffn ? Math.floor(l.index / size) + 1 : Math.ceil(l.index / size),
  }
}
