import { outputProjection } from "./mechanisms/flash.ts"
import { latentWidth, expertWidth, type Layer, type Model } from "./model.ts"
import type { Step } from "./steps.ts"

// Count logical scalar weights. Projection storage formats and quantization scales are independent.
export function metrics(m: Model, l: Layer, s: Step) {
  if (m.flash && s.outputProjection) {
    const o = outputProjection(m)
    return {
      title: "输出投影",
      total: o.parameters,
      active: null,
      formula: `${o.groups}\\times ${o.width}\\times ${o.rank}+${o.joined}\\times ${m.dim}`,
      note: "仅计 wo_a 和 wo_b 的逻辑权重。",
    }
  }
  if (s.part === "moe") {
    const single = 3 * m.dim * l.intermediate
    const routed = 3 * expertWidth(m, l) * l.intermediate
    // The latent pair runs once per token, outside the top-k expert dispatch.
    const latent = l.experts ? (latentWidth(m) ?? 0) : 0
    const pair = 2 * m.dim * latent
    const total = routed * Math.max(1, l.experts) + single * l.shared + pair
    const active = routed * Math.max(1, l.top) + single * l.shared + pair
    if (latent)
      return {
        title: "LatentMoE 投影",
        total,
        active,
        formula: String.raw`3 \times ${l.intermediate}(${l.experts}\times ${latent}+${l.shared}\times ${m.dim})+2\times ${m.dim}\times ${latent}`,
        note: `每个 Token 激活 ${l.top} 个路由专家和 ${l.shared} 个共享专家。总数与激活数均含外层降维和升维投影（共 ${pair.toLocaleString("en-US")} 个参数），不含路由器和归一化权重。`,
      }
    return {
      title: l.experts ? "专家投影" : "前馈投影",
      formula: `3 \\times ${m.dim} \\times ${l.intermediate}`,
      total,
      active,
      note: l.experts
        ? `共 ${l.experts + l.shared} 个专家，每个 Token 激活 ${l.top + l.shared} 个${l.shared ? "（含 " + l.shared + " 个共享专家）" : ""}。仅统计 Gate、Up 和 Down 投影。`
        : "统计 Gate、Up 和 Down 三个投影矩阵。",
    }
  }
  if (s.part === "engram" && m.memory && l.memory) {
    return {
      title: "记忆表",
      formula: `${l.memory} \\times ${m.memory.width}`,
      total: l.memory * m.memory.width,
      active: null,
      note: "仅计本层嵌入表，未包含投影和门控参数。查表可能有重复行。",
    }
  }
  if (s.part === "mhc" && m.streams > 1 && !m.gated) {
    const k = m.streams * (m.hy4 ? 2 : m.streams + 2)
    return {
      title: "系数投影",
      formula: `${m.streams} \\times ${m.dim} \\times ${k}`,
      total: m.streams * m.dim * k,
      active: null,
      note: m.flash
        ? "当前投影生成本次写回的 post、comb 和下一次读出的 pre。本次读出使用上一边界的 pre。"
        : "只计当前子层的一次系数投影，不含 bias、scale。",
    }
  }
  return null
}
