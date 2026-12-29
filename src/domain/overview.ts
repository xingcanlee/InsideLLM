import { attentionSink, sinkDescription } from "./mechanisms/terms.ts"
import { latentWidth, denseName, moeName, residualName, inLoop } from "./model.ts"
import { label, role, type Layer, type Model } from "./model.ts"
import { cedSection, sharing } from "./mechanisms/flash.ts"

export function describeLayer(m: Model, l: Layer) {
  const s = sharing(m, l)
  const tags = [l.attention, l.experts ? moeName(m) : "Dense", residualName(m)]
  const section = cedSection(m, l)
  if (section) tags.push(section.name)
  if (inLoop(m, l)) tags.push("Loop")
  if (l.ple) tags.push("PLE")
  if (l.memory) tags.push("Engram")
  if (l.draft) tags.push("DSpark")
  if (l.hash) tags.push("Hash")
  if (s.producer) tags.push("计算 KV")
  if (s.localIndex) tags.push("计算 Top-K")
  if (s.publishes) tags.push("生成候选池")
  if (s.reselect) tags.push("重算 Top-K")
  if (s.reuseKV) tags.push("复用 KV")
  if (s.reuseTopK) tags.push(s.indexOnly ? "复用 Top-K" : "复用 KV+Top-K")
  const tap = !l.draft && m.spark?.targets.includes(l.index)
  if (tap) tags.push("DSpark 输入")
  const name = label(l)
  const action = s.indexOnly
    ? s.localIndex
      ? "计算 Top-K"
      : "复用 Top-K"
    : s.publishes
      ? "KV + 候选池"
      : s.producer
        ? "KV + Top-K"
        : s.reselect
          ? "重算 Top-K"
          : s.reuseTopK
            ? "复用 KV+Top-K"
            : ""
  const summary =
    action || (l.draft || l.hash ? role(l) : l.attention + " / " + (l.experts ? moeName(m) : denseName(m)))
  const details = [
    section ? `CED · ${section.name} ${section.span}` : null,
    m.kimi ? `AttnRes · B${Math.floor(l.index / m.kimi.block)}` : null,
    latentWidth(m) && l.experts ? `路由 Latent 维度 ${latentWidth(m)}，共享专家维度 ${m.dim}` : null,
    inLoop(m, l) ? `循环 ${m.loop!.cycles} 轮，第二轮额外读取 ${m.loop!.window} 个局部位置` : null,
    l.memory ? "Engram 在进入 Attention 前注入记忆" : null,
    s.indexOnly
      ? "本层独立计算 MLA 的 KV"
      : s.producer
        ? l.ratio === 1
          ? "由编码器输出逐位置投影全局 KV，不压缩"
          : `按 ${l.ratio}:1 压缩全局 KV`
        : s.reuseKV
          ? `复用 L${s.kv} 的全局 KV`
          : l.draft
            ? `读取 DS${l.index} 的主干窗口和 Draft 块`
            : m.hy4?.flash && l.attention === "DSA"
              ? `IndexPool · ${m.hy4.flash.pool.size} 个位置一组，保留当前组`
              : m.window
                ? `窗口 ${m.window} 个位置`
                : m.blockSize && l.attention !== "GDN"
                  ? `每块 ${m.blockSize} 个位置，最多选择 ${l.attention === "QSA" ? m.budget / m.blockSize : m.budget} 块`
                  : (l.attention === "KDA" || l.attention === "GDN") && m.linear
                    ? `${m.linear.keys} 个 K 头，${m.linear.values} 个 V 头`
                    : l.attention === "GQA"
                      ? `每 ${m.heads / m.kvHeads} 个 Q 头共享一组 KV`
                      : `${m.heads} 个 Q 头`,
    s.reselect
      ? `在 L${s.candidate} 的候选池内重算 Top-${m.budget}`
      : s.localIndex
        ? `本层运行 Indexer，计算 Top-${m.budget}`
        : s.reuseTopK
          ? `复用 L${s.index} 的 Top-K`
          : null,
    s.publishes ? `生成至多 ${m.candidate!.blocks} 个候选块，每块 ${m.candidate!.size} 个位置` : null,
    l.experts ? `路由专家 ${l.top} / ${l.experts}${l.shared ? `，共享专家 ${l.shared}` : ""}` : "稠密前馈",
    tap ? "DSpark 在此层输入处抽取残差" : null,
  ].filter(Boolean)
  const secondary = action || (l.hash ? "哈希路由" : "")
  return {
    action,
    secondary,
    layer: l,
    name,
    summary,
    tags,
    details,
    sharing: s,
    text: [
      name,
      summary,
      ...tags,
      ...(section ? ["CED", section.decoder ? "Decoder" : "Causal Encoder"] : []),
      ...(s.reuseTopK ? ["复用 Top-K", "全复用", `Top-K L${s.index}`] : []),
      ...(s.reuseKV ? [`KV L${s.kv}`, "全局 KV", "Global KV"] : []),
    ]
      .join(" ")
      .toLowerCase(),
  }
}

// Split only at structural boundaries. A repeated or alternating local block can
// wrap anywhere. Keep shared KV rows separate and pack whole index-only groups.
export function overviewBands(m: Model, capacity = 8) {
  const bands: { rows: Layer[][] }[] = []
  const shared = (l: Layer) => [l.kv, l.selection].some((i) => i !== null && i !== l.index)
  const publishers = new Set(m.layers.filter(shared).flatMap((l) => [l.kv, l.selection]))
  const indexGroupSize = new Map<number, number>()
  for (const l of m.layers)
    if (l.kv === null && l.selection !== null)
      indexGroupSize.set(l.selection, 1 + (indexGroupSize.get(l.selection) ?? 0))
  function linked(l: Layer) {
    return l.kv !== null && (shared(l) || publishers.has(l.index))
  }
  for (const l of m.layers) {
    let band = bands.at(-1)
    const prev = band?.rows.at(-1)?.at(-1)
    if (
      !band ||
      !prev ||
      inLoop(m, prev) !== inLoop(m, l) ||
      prev.experts !== l.experts ||
      prev.shared !== l.shared ||
      prev.top !== l.top ||
      prev.hash !== l.hash ||
      prev.intermediate !== l.intermediate ||
      linked(prev) !== linked(l) ||
      ((linked(prev) || linked(l)) && (prev.ratio !== l.ratio || prev.attention !== l.attention))
    ) {
      band = { rows: [] }
      bands.push(band)
    }
    const row = band.rows.at(-1)
    if (
      !row ||
      row.length >= capacity ||
      (l.selection === l.index &&
        l.kv === null &&
        (row.length + (indexGroupSize.get(l.index) ?? 1) > capacity || row[0].selection !== row[0].index)) ||
      (linked(l) && (row[0].selection !== l.selection || row[0].kv !== l.kv))
    )
      band.rows.push([l])
    else row.push(l)
  }
  for (const band of bands) {
    // Narrow screens can split a KV sharing cycle, but never join two cycles.
    for (let i = 1; i < band.rows.length; i++) {
      const prev = band.rows[i - 1],
        row = band.rows[i]
      if (
        row[0].kv !== null &&
        row[0].kv === prev[0].kv &&
        row[0].selection === prev[0].selection &&
        row.length + 1 < prev.length
      )
        row.unshift(...prev.splice(Math.ceil((prev.length + row.length) / 2)))
    }
  }
  return bands
}

export const terms: Record<string, string> = {
  [attentionSink]: sinkDescription,
  d: "每个 Token 的隐藏向量维度。残差流数表示并行传递的向量数。",
  CED: "Causal Encoder-Decoder。解码器各层共享由因果编码器输出投影得到的全局 KV，独立计算局部滑窗 KV。按论文的有界重放策略，无前缀缓存命中时，Prefill 只在解码器重放 Prompt 的最后一个窗口，Decode 的每个新 Token 经过全部主干层。",
  SWA: "只访问局部滑动窗口。Draft 阶段还可访问当前 Draft 块。",
  CSA2: "局部滑窗和全局 KV 共同参与注意力。深蓝表示本层选 Top-K，浅蓝表示复用。下方短条表示每 6 个位置对应的压缩条目数，2:1 为 3 条，1:1 为 6 条。",
  "计算 KV": "本层计算全局 KV。2:1 将两个位置压缩为 1 条，1:1 保留原始位置。",
  "复用 KV": "读取已有的全局 KV。部分层会用自己的 Q 重算 Top-K。",
  "计算 Top-K": "本层运行 Indexer，按得分选出注意力要读取的位置。",
  生成候选池: "本层计算全局 KV 和 Top-K，同时筛出候选块，供后续层重算 Top-K。",
  "重算 Top-K": "复用全局 KV，用本层的 Q 在候选池内重新打分，选出 Top-K。",
  "复用 KV+Top-K": "全局 KV 和 Top-K 都复用已有结果，可以来自不同层。局部滑窗 KV 仍由本层计算。",
  "复用 Top-K": "各层只共享 Top-K 位置，MLA 的 KV 由每层独立计算。",
  Engram: "根据相邻 Token 查找记忆，按门控结果更新残差。",
  iHC: "加权读出多路残差。每条原始残差保持独立，再按门控值写回子层输出。",
  mHC: "跨多路残差进行加权读出、混合和写回。",
  MoE: "浅色为本次选中的路由专家，深色为共享专家。聚焦层号可查看数量。",
  DSpark: "对目标层的输入残差求均值，拼接投影后供各 Draft 阶段生成上下文 KV。",
  Markov: "用前一 Token 修正当前位置的采样分布。",
  MSA: "逐块取索引最大分数，选择若干块执行稀疏注意力。",
  QSA: "用压缩索引检索完整块，额外读取未完成块中的可见位置。",
  PLE: "融合多个阶数的哈希嵌入，通过门控与空洞卷积注入残差。",
  "Gated residual": "使用低秩门控进行多路读出，写回时保留每条原始残差。",
  GQA: "多个 Q 头共用同一组 K 和 V。",
  KDA: "Kimi Delta Attention，逐通道衰减并更新每个头的循环状态。",
  LatentMoE: "路由专家在低维空间计算，加权汇总后升维。共享专家保留原维度。",
  AttnRes: "在已存残差块与当前块前缀上做深度注意力，按权重汇总各块。",
  Loop: "同一组层使用相同权重执行两轮。每轮入口根据归一化输入生成门控值，控制出口保留的更新量。第二轮联合读取首轮稀疏 KV 与本轮滑窗。",
  GDN: "Gated DeltaNet，通过门控的 Delta 规则更新状态。",
  MLA: "用低秩 Latent 压缩 K 和 V，额外的共享 Key 可按模型配置使用 RoPE。",
  DSA: "使用稀疏索引选取历史位置。",
  CSA: "局部滑窗与稀疏压缩 KV 联合读取。",
  HCA: "读取局部滑窗以及全部可见的高压缩 KV。",
  Hash: "按 Token ID 查表选择路由专家。",
  Dense: "所有位置使用同一个前馈网络。",
  Residual: "旁路残差与子层输出相加。",
}
