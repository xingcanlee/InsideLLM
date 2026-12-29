import { outputProjection } from "./mechanisms/flash.ts"
import { attentionHeads, gatedShared, residualPlan, type Model, type Layer } from "./model.ts"
import { ffnWeights } from "./mechanisms/ffn.ts"

// Logical scalar weights, before runtime sharding or packing. Grouped inputs
// and outputs below follow the shapes in the layer and operator views.
function attentionWeights(m: Model, l: Layer) {
  const { dim: d, width, qRank, kvRank, vHead } = m
  const heads = attentionHeads(m, l)
  if (l.attention === "GDN" || l.attention === "KDA") {
    const x = m.linear!
    const k = x.keys * x.kWidth,
      v = x.values * x.vWidth
    // Q/K/V, output gate, output projection and depthwise convolution.
    const base = d * (2 * k + 3 * v) + (2 * k + v) * x.kernel
    return base + (l.attention === "GDN" ? 2 * d * x.values : d * (x.kWidth + x.values) + x.kWidth * k)
  }
  if (!qRank) {
    const gate = m.linear ? heads : 0
    return d * width * (2 * heads + 2 * m.kvHeads + gate)
  }
  const query = qRank * (d + heads * width)
  if (kvRank) {
    const shared = m.kimi?.extraKey ?? m.rope
    const kv = d * (kvRank + shared) + kvRank * heads * (width - shared + vHead)
    const output = heads * vHead * d * (m.kimi || m.hy4 ? 2 : 1)
    return query + kv + output
  }
  // In the compressed family each layer has its own window projection.
  // The long-range cache is produced only once at its source layer.
  const grouped = outputProjection(m).parameters
  const compressor = l.kv !== l.index ? 0 : l.ratio === 4 ? 4 : l.ratio === 1 ? 1 : 2
  return query + grouped + (1 + compressor) * d * width
}

function indexWeights(m: Model, l: Layer) {
  if (l.selection !== null && l.selection !== l.index) return 0
  const { dim: d, indexWidth: w, indexHeads: h } = m
  const queryAndScore = m.qRank * h * w + d * h
  switch (l.attention) {
    case "DSA":
      return queryAndScore + d * w + (m.hy4?.flash ? 2 * w * w : 0)
    case "CSA":
      return queryAndScore + 4 * d * w
    case "CSA2":
      return queryAndScore + (l.kv === l.index ? m.width * w : 0)
    case "MSA":
      return 2 * d * h * w
    case "QSA":
      return d * w * (h + m.gated!.indexKV)
    default:
      return 0
  }
}

type Part = { label: string; total: number; active: number }
export function parameters(m: Model) {
  const { dim: d, streams, spec } = m
  const parts: Part[] = []
  if (!spec.vocab || spec.tied == null || (m.qRank && !m.kvRank && !(spec.outputRank && spec.outputGroups))) {
    return { total: null, active: null, parts, scope: "缺少词表、权重共享或分组投影配置，无法估算。" }
  }
  function add(label: string, total: number, active = total) {
    if (total) parts.push({ label, total, active })
  }
  const vocab = spec.vocab * d
  add("词嵌入与 LM Head", spec.tied ? vocab : 2 * vocab, spec.tied ? vocab : vocab + d)
  let ffn = 0,
    selected = 0,
    routers = 0,
    attention = 0,
    index = 0,
    tables = 0,
    lookups = 0,
    memory = 0
  // Loop reuses the physical layer. Count one top-k selection per physical
  // MoE layer, without guessing how many expert IDs change on another pass.
  for (const l of m.layers) {
    const weights = ffnWeights(m, l)
    ffn += weights.total
    selected += weights.active
    routers += d * (l.experts + Number(!!l.shared && gatedShared(m)))
    attention += attentionWeights(m, l)
    index += indexWeights(m, l)
    if (l.memory && m.memory) {
      const { heads, max, width } = m.memory
      const row = heads * (max - 1) * width
      tables += l.memory * width
      lookups += row
      memory += row * (streams + 1) * d
    }
    if (l.ple && m.gated) {
      const { vocab, pleWidth, kernel } = m.gated
      // PLE uses different near-base prime bucket counts per hash head.
      tables += vocab * pleWidth
      lookups += pleWidth
      memory += pleWidth * (streams + 1) * d + streams * d * kernel
    }
  }
  add("注意力与输出投影", attention)
  add("稀疏索引", index)
  add("前馈与专家投影", ffn, selected)
  add("路由器与共享门", routers)
  add("记忆表", tables, lookups)
  add("记忆投影与卷积", memory)
  const residual = residualPlan(m)
  if (residual.kind === "iHC" || residual.kind === "mHC" || residual.kind === "Gated residual") {
    const width = residual.kind === "Gated residual" ? 2 * residual.rank + streams : residual.coefficients
    add("多流残差投影", 2 * m.layers.length * streams * d * width)
  }
  const scope =
    "按文本主干主要矩阵估算。单 Token 按一次全词表输出、输入查一行、每层 Top-K 与全部共享专家计算。" +
    (tables ? "记忆表按各头各查一行。" : "") +
    (m.flash ? "CED 激活量按 Decode 全主干估算，Prefill 的解码器重放范围随 Prompt 长度变化。" : "") +
    (m.gated ? "PLE 按基础词表估算。" : "") +
    (m.loop ? "循环层只计一次，不推断两轮专家集合。" : "") +
    "不含视觉编码器、Draft 分支、归一化、偏置与量化缩放因子等辅助参数。"
  return {
    total: parts.reduce((n, p) => n + p.total, 0),
    active: parts.reduce((n, p) => n + p.active, 0),
    scope,
    parts,
  }
}

export function weightLabel(n: number | null) {
  if (n === null) return "未确认"
  return "≈ " + Number((n / 1e9).toPrecision(4)) + " B"
}
