import type { Layer, Model } from "./model.ts"
import type { Step } from "./steps.ts"

// Count logical scalar weights. Projection storage formats and quantization scales are independent.
export function metrics(m: Model, l: Layer, s: Step) {
  if (s.part === "moe") {
    const single = 3 * m.dim * l.intermediate
    const total = single * Math.max(1, l.experts + l.shared)
    const active = single * Math.max(1, l.top + l.shared)
    return {
      title: l.experts ? "专家投影" : "前馈投影",
      formula: `3 × ${m.dim} × ${l.intermediate}`,
      total,
      active,
      note: l.experts
        ? `每份包含 gate、up、down。总计 ${l.experts + l.shared} 份，每 Token 使用 ${l.top + l.shared} 份，含共享分支。路由器与额外门控另计。`
        : "包含 gate、up、down 三个矩阵。",
    }
  }
  if (s.part === "engram" && m.memory && l.memory) {
    return {
      title: "记忆表",
      formula: `${l.memory} × ${m.memory.width}`,
      total: l.memory * m.memory.width,
      active: null,
      note: "仅计本层嵌入表，未包含投影和门控参数。查表可能有重复行。",
    }
  }
  if (s.part === "mhc" && m.streams > 1) {
    const k = m.streams * (m.streams + 2)
    return {
      title: "系数投影",
      formula: `${m.streams} × ${m.dim} × ${k}`,
      total: m.streams * m.dim * k,
      active: null,
      note: "只计当前子层的一次系数投影，不含 bias、scale。读出和写回共用这份结果。",
    }
  }
  return null
}
