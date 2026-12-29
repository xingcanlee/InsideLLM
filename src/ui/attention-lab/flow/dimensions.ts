import type { Phase } from "../../../domain/model"
import type { ArchSpec } from "./spec"

type Axis = readonly [symbol: string, value: number]
export type DimensionMode = "symbol" | "value"
export type Dimensions = ReturnType<typeof flowDimensions>

// Logical axes, independent of packed tokens and paged storage. N includes the
// current token. The memory panel and the numeric example cover one sequence.
export function flowDimensions(
  s: ArchSpec,
  phase: Phase,
  n: number,
  mode: DimensionMode,
  boundRead?: number,
) {
  function shape(...axes: Axis[]) {
    const symbol = axes.map(([name]) => name).join(" \\times ")
    const value = axes.map(([, size]) => size).join(" \\times ")
    return { tex: mode === "symbol" ? symbol : value, shapeTex: symbol + " = " + value }
  }
  const batch: Axis = ["B", 1]
  const one: Axis = ["1", 1]
  const context: Axis = ["N", n]
  const query = phase === "prefill" ? context : one
  const hidden: Axis = ["d", s.dim]
  const qHeads: Axis = ["H_q", s.qHeads]
  const kvHeads: Axis = s.arch === "mha" || s.arch === "delta" ? qHeads : ["H_{kv}", s.kvHeads]
  const vHeads: Axis = s.arch === "delta" ? ["H_v", s.stateHeads] : kvHeads
  const key: Axis = ["d_k", s.headDim]
  const value: Axis = ["d_v", s.vHeadDim]
  const qRank: Axis = ["r_q", s.qRank]
  const latent: Axis = ["r_{kv}", s.kvRank]
  const sharedKey: Axis = ["d_s", s.keyWidth]
  const combined: Axis = ["(r_{kv}+d_s)", s.kvRank + s.keyWidth]
  const content: Axis = ["d_c", s.headDim - s.keyWidth]
  const pair: Axis = ["(d_k+d_v)", s.headDim + s.vHeadDim]
  const compressed: Axis = ["N_c", Math.floor(n / s.ratio)]
  const window: Axis = ["N_w", Math.min(n, s.window)]
  const merged = (heads: Axis, width: Axis): Axis => [`(${heads[0]} \\cdot ${width[0]})`, heads[1] * width[1]]
  const limited = ["swa", "csa", "csa2", "blocks", "dsa"].includes(s.arch)
  const read = boundRead ?? exampleReadLimit(s, n)
  const keys: Axis = limited ? ["L", read] : context
  const sharedWidth: Axis = ["d_{kv}", s.archKvPerToken]
  const sharedWindow = shape(batch, window, sharedWidth)
  const blockWindow: Axis = ["N_w", s.blockSize ? (s.qsa ? n % s.blockSize : ((n - 1) % s.blockSize) + 1) : 0]
  const indexHeads: Axis = ["H_I", s.indexHeads]
  const indexWidth: Axis = ["d_I", s.indexWidth]
  const legend: [Axis, string][] = [[batch, "批量大小"]]
  if (s.arch !== "rope") legend.push([context, "含当前 Token 的上下文长度"])
  legend.push([hidden, "隐藏维度"])
  if (s.arch !== "rope") legend.push([qHeads, "Q 头数"])
  if (["gqa", "swa", "blocks"].includes(s.arch)) legend.push([kvHeads, "KV 头数"])
  if (s.arch === "delta") legend.push([vHeads, "V 头与状态头数"])
  legend.push([key, "每个 Q / K 头的 head_dim"], [value, "每个 V 头的 head_dim"])
  if (["mla", "dsa", "csa", "csa2"].includes(s.arch))
    legend.push([qRank, "Q 低秩维度"], [latent, "KV Latent 维度"])
  if (s.arch === "mla" || s.arch === "dsa")
    legend.push([sharedKey, "共享 Key 维度"], [content, "内容 Key 维度"])
  if (s.arch === "csa" || s.arch === "csa2") legend.push([compressed, "已完成的压缩条目数"])
  if (s.arch === "swa" || s.arch === "csa" || s.arch === "csa2")
    legend.push([window, "滑窗内的有效 Token 数"])
  if (s.swaShared) legend.push([sharedWidth, "每个位置共享的缓存维度"])
  if (s.arch === "blocks") legend.push([blockWindow, "当前局部块内的有效位置数"])
  if (limited) legend.push([keys, "单步查询读取的位置数上限"])
  if (s.arch === "dsa" || (s.arch === "csa" && !s.hca))
    legend.push([indexHeads, "索引头数"], [indexWidth, "索引头维度"])
  return {
    n,
    // Only the hidden-state bars use depth for token positions. Cap the two backing sheets.
    sequenceStack: Math.min(2, query[1] - 1),
    windowEntries: window[1],
    longEntries: compressed[1],
    blockEntries: blockWindow[1],
    legend,
    read,
    limited,
    input: shape(batch, query, hidden),
    wq: shape(hidden, merged(qHeads, key)),
    wk: shape(hidden, merged(kvHeads, key)),
    wv: shape(hidden, merged(vHeads, value)),
    q: shape(batch, qHeads, query, key),
    k: shape(batch, kvHeads, query, key),
    v: shape(batch, vHeads, query, value),
    kCache: shape(batch, kvHeads, context, key),
    vCache: shape(batch, kvHeads, context, value),
    scores: shape(batch, qHeads, query, keys),
    readout: shape(batch, qHeads, query, value),
    joined: shape(batch, query, merged(qHeads, value)),
    wo: shape(merged(s.arch === "delta" ? vHeads : qHeads, value), hidden),
    state: shape(batch, vHeads, key, value),
    wDown: shape(hidden, qRank),
    wUp: shape(qRank, merged(qHeads, key)),
    qLatent: shape(batch, query, qRank),
    wLatent: shape(hidden, latent),
    wCombined: shape(hidden, combined),
    kv: shape(batch, query, latent),
    kvFull: shape(batch, context, latent),
    kvCombined: shape(batch, query, combined),
    latentCache: shape(batch, context, combined),
    longCache: shape(batch, compressed, latent),
    localCache: shape(batch, window, latent),
    winK: s.swaShared ? sharedWindow : shape(batch, kvHeads, window, key),
    winV: s.swaShared ? sharedWindow : shape(batch, kvHeads, window, value),
    blockCache: shape(batch, kvHeads, context, pair),
    blockLocal: shape(batch, kvHeads, blockWindow, pair),
    gathered: shape(keys, latent),
    // RoPE geometry keeps one head and compares two positions independently.
    position: shape(batch, one, hidden),
    headKey: shape(batch, one, key),
    headValue: shape(batch, one, value),
    wHeadKey: shape(hidden, key),
    wHeadValue: shape(hidden, value),
    // Local demonstrations explicitly fix a sample and, for absorption, a head.
    groupInput: shape(["4", 4], hidden),
    groupOutput: shape(one, latent),
    contentQuery: shape(query, content),
    upKey: shape(latent, content),
    expandedKey: shape(context, content),
    latentRows: shape(context, latent),
    transposedRows: shape(latent, context),
    absorbed: shape(one, latent),
    contentScores: shape(query, context),
    indexQuery: shape(indexHeads, indexWidth),
    indexKeys: shape(["6", 6], indexWidth),
  }
}

// Bound diagrams use queryBounds, including hybrid layers and shared pools.
function exampleReadLimit(s: ArchSpec, n: number) {
  const window = Math.min(n, s.window)
  switch (s.arch) {
    case "csa":
    case "csa2":
      return window + Math.min(Math.floor(n / s.ratio), s.topK)
    case "swa":
      return window
    case "dsa":
      return Math.min(n, s.topK)
    case "blocks":
      return Math.min(n, s.topBlocks * s.blockSize + ((n - 1) % s.blockSize) + 1)
    default:
      return n
  }
}
