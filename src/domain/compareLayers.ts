import { inLoop, type Layer, type Model } from "./model.ts"

type Target = {
  layer: number
  step: "attn" | "ffn" | "memory"
  label: string
  different: boolean
}

// Compare identical physical indices only. A shared transition is worth visiting
// even when all models make it together, but isn't a difference.
export function comparisonTargets(models: Model[]) {
  const targets: Target[] = []
  if (models.length < 2) return targets
  const common = Math.min(...models.map((m) => m.layers.length))
  const first = (matches: (l: Layer, m: Model) => boolean) => {
    for (let i = 0; i < common; i++) if (models.some((m) => matches(m.layers[i], m))) return i
    return -1
  }
  const differs = (i: number, field: (l: Layer, m: Model) => unknown) =>
    new Set(models.map((m) => field(m.layers[i], m))).size > 1
  function add(layer: number, step: Target["step"], label: string, different: boolean) {
    if (layer < 0 || targets.some((t) => t.layer === layer && t.step === step)) return
    targets.push({ layer, step, label, different })
  }

  const loop = first((l, m) => inLoop(m, l))
  if (loop >= 0)
    add(
      loop,
      "attn",
      "循环起点",
      differs(loop, (l, m) => inLoop(m, l)),
    )
  const shared = (l: Layer) =>
    [l.kv, l.selection, l.candidates].map((n) => (n !== l.index ? n : null)).join("/")
  const memory = (l: Layer) => (l.ple ? "PLE" : l.memory ? "Engram" : "")
  const sparse = (l: Layer) => !!l.experts
  const attention = (l: Layer) => l.attention
  for (let i = 0; i < common; i++) {
    if (differs(i, attention)) add(i, "attn", "注意力差异", true)
    else if (differs(i, shared)) add(i, "attn", "跨层复用", true)
    else if (differs(i, sparse)) add(i, "ffn", "前馈差异", true)
    else if (differs(i, memory)) add(i, "memory", "记忆差异", true)
    else continue
    break
  }
  const change = first((l, m) => l.index > 0 && l.attention !== m.layers[l.index - 1].attention)
  if (change >= 0) add(change, "attn", "注意力切换", differs(change, attention))
  const ffn = first((l, m) => !!l.experts && l.index > 0 && !m.layers[l.index - 1].experts)
  if (ffn >= 0) add(ffn, "ffn", "Dense → MoE", differs(ffn, sparse))
  const source = first((l) => [l.kv, l.selection, l.candidates].some((n) => n !== null && n !== l.index))
  if (source >= 0) add(source, "attn", "跨层复用", differs(source, shared))
  const remembered = first((l) => !!memory(l))
  if (remembered >= 0) add(remembered, "memory", "条件记忆", differs(remembered, memory))
  add(0, "attn", "首层", false)
  return targets
}
