import type { Model, Layer } from "./model.ts"
import { label } from "./model.ts"
export type Answer = "unknown" | "yes" | "no"
export type Hardware = "unknown" | "A3" | "A5"
export type Scenario = {
  device: Hardware
  hbm: Answer
  rotated: Answer
  bf16: Answer
  cube: Answer
  gemm: Answer
  masked: Answer
  local: Answer
}
export const defaults: Scenario = {
  device: "unknown",
  hbm: "unknown",
  rotated: "unknown",
  bf16: "unknown",
  cube: "unknown",
  gemm: "unknown",
  masked: "unknown",
  local: "unknown",
}
export function gate(s: Scenario) {
  if (s.hbm === "yes") return "hbm_engram_gate"
  if (s.hbm === "unknown") return "优先检查 packed 输入与 HBM 权重"
  if (s.device === "unknown" || s.rotated === "unknown") return "待确认设备与旋转权重"
  if (s.rotated === "yes" && s.device === "A3") return "fused_engram_gate_a3"
  if (s.rotated === "no" && s.device === "A5") return "fused_engram_gate"
  return "engram_gate · 通用路径"
}

export function mega(m: Model, from: number, to: number, s: Scenario) {
  if (m.id !== "dsv41" || !m.layers[from] || !m.layers[to] || to < from || to > from + 1)
    return { status: "unmapped", reason: "无对应规则" }
  if (from !== to && m.layers[to].memory) return { status: "blocked", reason: "Engram 须先更新残差" }
  if (s.device === "A3" || m.streams !== 4 || m.dim % 1024 || !m.iterations)
    return { status: "blocked", reason: "设备能力或形状不满足" }
  const guards: [Answer, string][] = [
    [s.cube, "Cube 核"],
    [s.gemm, "DeepGEMM"],
    [s.bf16, "BF16"],
    [s.masked === "unknown" ? "unknown" : s.masked === "no" ? "yes" : "no", "非 masked MC2"],
  ]
  const failed = guards.find(([result]) => result === "no")
  if (failed) return { status: "blocked", reason: failed[1] + " 条件不满足" }
  const missing = guards.filter(([r]) => r === "unknown").map(([, k]) => k)
  if (s.device === "unknown") missing.unshift("设备")
  return missing.length
    ? { status: "unknown", reason: missing.join("、") }
    : { status: "eligible", reason: "满足列出的基础条件" }
}
export function boundaries(m: Model, l: Layer, s: Scenario) {
  if (l.draft || m.id !== "dsv41") return []
  const i = l.index
  return [
    [i - 1, i],
    [i, i],
    [i, i + 1],
  ]
    .filter(([from, to]) => m.layers[from] && m.layers[to])
    .map(([from, to]) => ({
      from,
      to,
      title: from === to ? label(l) + " Attention → FFN" : `L${from} FFN → L${to} Attention`,
      inside: from === to,
      ...mega(m, from, to, s),
    }))
}
