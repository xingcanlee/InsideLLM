import { attentionPlan } from "../mechanisms/attention.ts"
import { sharing } from "../mechanisms/flash.ts"
import { poolBudget } from "../mechanisms/hunyuan.ts"
import { attentionHeads, inLoop } from "../model.ts"
import type { LabLesson } from "./scenes.ts"

export type MemoryBudget = {
  contextLen: number
  storageBytes: number
  baselineBytes: number
  savingRatio: number
  isRecurrent: boolean
  reusesLongKV: boolean
  kvSourceLayer: number | null
  windowEntries: number
  longEntries: number
  indexerScoredEntries: number
  candidatePoolEntries: number
  mainReadUpperBound: number
  elementsPerToken: number
  storageLabel: string
  complexityLabel: string
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B"
  const units = ["B", "KB", "MB", "GB", "TB"]
  let v = bytes
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  if (i === 0) return `${Math.round(v)} B`
  const digits = v >= 100 ? 0 : v >= 10 ? 1 : 2
  return `${v.toFixed(digits)} ${units[i]}`
}

export function formatContext(n: number): string {
  if (n >= 1048576 && n % 1048576 === 0) return `${n / 1048576}M`
  if (n >= 1048576) return `${(n / 1048576).toFixed(1)}M`
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}K`
  if (n >= 1024) return `${(n / 1024).toFixed(1)}K`
  return String(n)
}

export function computeBudget(
  lesson: Pick<LabLesson, "scene" | "m" | "l">,
  contextLen: number,
  overrideKvGroups?: number,
): MemoryBudget {
  const { m, l, scene } = lesson
  const N = Math.max(1, Math.floor(contextLen))
  const bf16 = 2
  const plan = attentionPlan(m, l)
  const share = sharing(m, l)

  const baselineHeadDim = m.vHead || m.width || Math.max(64, Math.floor(m.dim / Math.max(1, plan.heads)))
  const baselineBytes = 2 * N * Math.max(1, plan.heads) * baselineHeadDim * bf16

  let storageBytes = 0
  let isRecurrent = false
  let reusesLongKV = false
  let kvSourceLayer: number | null = null
  let windowEntries = 0
  let longEntries = 0
  let indexerScoredEntries = 0
  let candidatePoolEntries = 0
  let mainReadUpperBound = N
  let elementsPerToken = 0
  let storageLabel = "单层 KV Cache (BF16)"
  let complexityLabel = "O(N)"

  const effectiveAttention =
    scene === "delta" && l.attention !== "GDN" && l.attention !== "KDA"
      ? "GDN"
      : scene === "mla" && l.attention !== "MLA" && l.attention !== "DSA"
        ? "MLA"
        : l.attention

  switch (effectiveAttention) {
    case "GDN":
    case "KDA": {
      isRecurrent = true
      const lin = m.linear
      const stateElems = lin
        ? lin.values * lin.kWidth * lin.vWidth +
          Math.max(0, lin.kernel - 1) * (2 * lin.keys * lin.kWidth + lin.values * lin.vWidth)
        : Math.max(1, m.heads) * baselineHeadDim * baselineHeadDim
      storageBytes = stateElems * bf16
      windowEntries = 0
      longEntries = 0
      indexerScoredEntries = 0
      candidatePoolEntries = 0
      mainReadUpperBound = 1
      elementsPerToken = stateElems
      storageLabel = "单层固定循环状态 (BF16)"
      complexityLabel = "O(1)"
      break
    }

    case "MLA": {
      const rank = m.kvRank || 512
      const keyW = plan.keyWidth || m.rope || 64
      elementsPerToken = rank + keyW
      storageBytes = N * elementsPerToken * bf16
      windowEntries = 0
      longEntries = N
      indexerScoredEntries = 0
      candidatePoolEntries = 0
      mainReadUpperBound = N
      storageLabel = "单层 MLA Latent 缓存 (BF16)"
      complexityLabel = "O(N · d_c)"
      break
    }

    case "DSA": {
      const rank = m.kvRank || 512
      const keyW = plan.keyWidth || m.rope || 64
      elementsPerToken = rank + keyW
      longEntries = N
      windowEntries = inLoop(m, l) ? Math.min(N, m.loop!.window) : 0
      // Loop slots share projections, but their KV entries occupy distinct banks.
      storageBytes = (longEntries + windowEntries) * elementsPerToken * bf16
      candidatePoolEntries = 0
      if (share.reuseTopK) {
        indexerScoredEntries = 0
      } else if (plan.pool) {
        indexerScoredEntries = Math.floor((N - 1) / plan.pool.size)
      } else {
        indexerScoredEntries = N
      }
      if (plan.pool) {
        mainReadUpperBound = Math.min(N, poolBudget(plan.pool, N - 1).visible)
      } else {
        const sparseBudget = m.budget ? Math.min(N, m.budget) : N
        mainReadUpperBound = inLoop(m, l) ? sparseBudget + windowEntries : sparseBudget
      }
      storageLabel = windowEntries ? "首轮 MLA + 第二轮滑窗 (BF16)" : "单层 MLA Latent 缓存 (BF16)"
      complexityLabel = windowEntries ? "O((N + W) · d_c) 存 / O(K + W) 读" : "O(N · d_c) 存 / O(K) 读"
      break
    }

    case "CSA2": {
      const win = m.window || 128
      const ratio = l.ratio || 1
      windowEntries = Math.min(N, win)
      longEntries = ratio > 1 ? Math.floor(N / ratio) : N
      reusesLongKV = share.reuseKV
      kvSourceLayer = share.kv
      const ownedEntries = windowEntries + (share.producer ? longEntries : 0)
      elementsPerToken = m.width
      storageBytes = ownedEntries * m.width * bf16
      candidatePoolEntries =
        m.candidate && (share.publishes || share.reselect)
          ? Math.min(longEntries, m.candidate.blocks * m.candidate.size)
          : 0
      if (share.reuseTopK) {
        indexerScoredEntries = 0
      } else if (share.reselect) {
        indexerScoredEntries = candidatePoolEntries
      } else {
        indexerScoredEntries = longEntries
      }
      const longRead = m.budget ? Math.min(longEntries, m.budget) : longEntries
      mainReadUpperBound = windowEntries + longRead
      storageLabel = share.producer ? "本层窗口 + 全局 KV (BF16)" : `本层窗口 KV（复用 L${share.kv} 全局 KV）`
      complexityLabel = share.producer ? "O(W + N/r) 存 / O(W + K) 读" : "O(W) 增量写入 / O(W + K) 读取"
      break
    }

    case "CSA":
    case "HCA": {
      const win = m.window || 128
      const ratio = l.ratio || (effectiveAttention === "HCA" ? 128 : 4)
      windowEntries = Math.min(N, win)
      longEntries = Math.floor(N / ratio)
      elementsPerToken = m.width
      storageBytes = (windowEntries + longEntries) * m.width * bf16
      indexerScoredEntries = effectiveAttention === "HCA" ? 0 : longEntries
      candidatePoolEntries = 0
      const longRead =
        effectiveAttention === "HCA" ? longEntries : m.budget ? Math.min(longEntries, m.budget) : longEntries
      mainReadUpperBound = windowEntries + longRead
      storageLabel = "单层窗口 + 压缩 KV (BF16)"
      complexityLabel = effectiveAttention === "HCA" ? "O(W + N/r)" : "O(W + N/r) 存 / O(W + K) 读"
      break
    }

    case "SWA": {
      const win = m.window || 128
      windowEntries = Math.min(N, win)
      longEntries = 0
      indexerScoredEntries = 0
      candidatePoolEntries = 0
      mainReadUpperBound = windowEntries
      if (plan.gatedMLA) {
        elementsPerToken = m.kvRank + m.rope
      } else if (m.kvHeads === 1) {
        elementsPerToken = m.width
      } else {
        elementsPerToken = 2 * m.kvHeads * m.width
      }
      storageBytes = windowEntries * elementsPerToken * bf16
      storageLabel = "单层定长滑窗 KV (BF16)"
      complexityLabel = "O(W)"
      break
    }

    case "MSA":
    case "QSA": {
      const kvH =
        overrideKvGroups !== undefined
          ? Math.max(1, Math.min(m.heads, Math.floor(overrideKvGroups)))
          : m.kvHeads
      const blockSize = m.blockSize || 4
      elementsPerToken = 2 * kvH * m.width
      storageBytes = N * elementsPerToken * bf16
      windowEntries = effectiveAttention === "QSA" ? N % blockSize : ((N - 1) % blockSize) + 1
      longEntries = N
      candidatePoolEntries = 0
      indexerScoredEntries = effectiveAttention === "QSA" ? Math.floor(N / blockSize) : N
      const budgetTokens = effectiveAttention === "MSA" ? (m.budget || 16) * blockSize : m.budget || 2048
      mainReadUpperBound = Math.min(N, budgetTokens + windowEntries)
      storageLabel = "单层 GQA KV Cache (BF16)"
      complexityLabel = "O(N) 存 / O(B·b) 读"
      break
    }

    case "GQA": {
      const kvH =
        overrideKvGroups !== undefined
          ? Math.max(1, Math.min(m.heads, Math.floor(overrideKvGroups)))
          : m.kvHeads
      elementsPerToken = 2 * kvH * m.width
      storageBytes = N * elementsPerToken * bf16
      windowEntries = 0
      longEntries = N
      indexerScoredEntries = 0
      candidatePoolEntries = 0
      mainReadUpperBound = N
      storageLabel =
        kvH === m.heads
          ? "单层 MHA KV Cache (BF16)"
          : kvH === 1
            ? "单层 MQA KV Cache (BF16)"
            : `单层 GQA (${kvH} KV 头) Cache (BF16)`
      complexityLabel = "O(N)"
      break
    }
  }

  const savingRatio = storageBytes > 0 ? baselineBytes / storageBytes : 1

  return {
    contextLen: N,
    storageBytes,
    baselineBytes,
    savingRatio,
    isRecurrent,
    reusesLongKV,
    kvSourceLayer,
    windowEntries,
    longEntries,
    indexerScoredEntries,
    candidatePoolEntries,
    mainReadUpperBound,
    elementsPerToken,
    storageLabel,
    complexityLabel,
  }
}

// Single-query bounds use the same history counts as the memory panel.
// A loop has two independent score shapes. DSpark adds the entire draft block.
export function queryBounds(lesson: Pick<LabLesson, "scene" | "m" | "l">, contextLen: number) {
  const { m, l } = lesson
  const budget = computeBudget(lesson, contextLen)
  const { mainReadUpperBound, windowEntries } = budget
  const loop = inLoop(m, l)
  const first = loop
    ? mainReadUpperBound - windowEntries
    : mainReadUpperBound + (l.draft ? m.spark!.block : 0)
  return { budget, heads: attentionHeads(m, l), first, second: loop ? mainReadUpperBound : undefined }
}
