import type { Model, Layer } from "./model.ts"
import type { StepId } from "./steps.ts"

// One physical boundary can be visible from either adjacent module. Only the
// residual steps contain the mHC operators themselves.
export function boundaries(m: Model, l: Layer, step: StepId) {
  if (!m.flash || l.draft) return []
  const i = l.index
  const pairs: [number, number][] = []
  if (i > 0 && ["memory", "read", "attn"].includes(step)) pairs.push([i - 1, i])
  if (["attn", "inject", "mix", "ffn"].includes(step)) pairs.push([i, i])
  if (m.layers[i + 1] && (step === "ffn" || step === "write")) pairs.push([i, i + 1])
  return pairs.map(([from, to]) => {
    const inside = from === to
    const blocker =
      !inside && m.layers[to].memory
        ? `L${to} 的 Engram 必须先更新残差，不能跨过它准备 Attention 输入。`
        : m.streams !== 4 || m.dim % 1024 !== 0 || m.iterations < 1
          ? "要求 4 路残差流、隐藏维度为 1024 的整数倍，且至少进行一次 Sinkhorn 迭代。"
          : null
    return {
      from,
      to,
      inside,
      blocker,
      title: inside ? `L${from} Attention → FFN` : `L${from} FFN → L${to} Attention`,
    }
  })
}

export const megaDescription = "将残差写回、下一模块的多流读出和 RMSNorm 合并，减少中间张量读写。"
export const gateDescription =
  "合并打分、门值计算与残差更新。输入已打包且存在 HBM 门控权重时，优先走 HBM 分支。"

// Only mark logical operations on paths that can actually be fused.
export function operatorFusion(m: Model, l: Layer, step: StepId) {
  if (!m.flash || l.draft) return
  if (step === "memory" && l.memory)
    return { label: "Engram Gate", text: gateDescription, members: ["dot", "sqrt", "gate", "update"] }
  if (!["read", "mix", "inject", "write"].includes(step)) return
  const boundary = boundaries(m, l, step)[0]
  if (!boundary) return
  return {
    label: "Mega-mHC · " + boundary.title,
    text: boundary.blocker ?? "满足运行条件时可融合。" + megaDescription,
    members: boundary.blocker ? [] : ["reduce", "norm", "post", "sum", "mix"],
  }
}
