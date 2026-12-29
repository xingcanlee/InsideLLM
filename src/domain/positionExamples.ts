import { attentionPlan } from "./mechanisms/attention"
import { defaultPosition, inLoop, type Layer, type Model } from "./model"
import type { StepId } from "./steps"

// A position is zero-based. A group of N tokens first completes at N - 1.
export function positionExamples(m: Model, l: Layer, step: StepId, gram: number) {
  const examples: { position: number; label: string; path?: 0 | 1 }[] = []
  function add(position: number, label: string, path?: 0 | 1) {
    if (position >= 0 && position < m.context && !examples.some((e) => e.position === position))
      examples.push({ position, label, path })
  }
  const attention = step === "attn" && l.attention !== "GDN" && l.attention !== "KDA"
  const memory = step === "memory" && (l.memory || l.ple)
  if (!attention && !memory && !(step === "ffn" && l.experts)) return examples

  add(0, "序列起点")
  if (memory) {
    if (l.ple && m.gated) {
      add(m.gated.max - 1, "完整 N-gram")
      add((m.gated.kernel - 1) * m.gated.max, "卷积窗口已满")
    } else {
      add(gram + 1, `完整 ${gram + 2}-gram`)
    }
  } else if (step === "ffn") {
    add(1, "第二个 Token")
  } else if (l.attention === "SWA" || l.ratio) {
    if (l.ratio > 1) add(l.ratio - 1, l.ratio === m.window ? "窗口填满 · 首个压缩条目" : "首个压缩条目", 1)
    add(m.window - 1, "窗口填满", 0)
    add(m.window, "首次滑动", 0)
    if (l.ratio && l.attention !== "HCA" && m.budget) add((m.budget + 1) * l.ratio - 1, "超出 Top-K", 1)
  } else if (l.attention === "DSA") {
    const pool = m.hy4?.flash?.pool
    if (pool) {
      add(pool.size, "首个历史组", 1)
      add(pool.groups * pool.size, "超出历史组上限", 1)
    } else if (m.loop && inLoop(m, l)) {
      add(m.loop.window - 1, "第二轮滑窗已满", 1)
      add(m.loop.window, "第二轮滑动", 1)
      add(m.budget, "超出 Top-K", 0)
    } else {
      add(m.budget, "超出 Top-K", 1)
    }
  } else if (m.blockSize && (l.attention === "MSA" || l.attention === "QSA")) {
    const size = m.blockSize
    add(size - 1, "首块填满")
    add(size, "进入第二块")
    // QSA indexes a block as it fills. MSA keeps the current block local until the next starts.
    const boundary = (attentionPlan(m, l).blocks! + 1) * size
    if (l.attention === "QSA") add(boundary - 1, "超出块数上限", 1)
    else add(boundary, "超出历史块上限", 1)
  }
  if (attention && (!l.ratio || l.attention === "HCA")) add(m.context - 1, "上下文末尾")
  add(Math.min(defaultPosition, m.context - 1), "默认位置")
  return examples
}

export function memoryExamples(m: Model) {
  return m.hy4 ? ["有效哈希", "无有效哈希"] : ["文本 Token", "图像 Token"]
}
