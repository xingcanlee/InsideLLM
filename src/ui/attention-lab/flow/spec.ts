import type { Layer, Model, Phase } from "../../../domain/model"
import type { SceneId } from "../../../domain/attention-lab/scenes"

export type SpineArch = "mha" | "gqa" | "mla" | "csa" | "csa2" | "rope" | "swa" | "dsa" | "blocks" | "delta"

export type DrillId =
  | "compressor"
  | "indexer"
  | "absorb"
  | "crosslayer"
  | "grouping"
  | "rope-geom"
  | "swa-ring"
  | "block-cmp"
  | "delta-decay"

export type NodeInspectInfo = {
  id: string
  title: string
  shapeTex?: string
  shape?: string
  detail: string
}

export type BuildStep = {
  id: string
  label: string
  caption: string
  formulaTex: string
}

export type ArchSpec = {
  arch: SpineArch
  title: string
  subtitle: string
  supportsPhase: boolean
  badges: { text: string; tone: "blue" | "teal" | "orange" }[]
  dim: number
  qHeads: number
  kvHeads: number
  headDim: number
  vHeadDim: number
  qRank: number
  kvRank: number
  ropeDim: number
  contentDim: number
  ratio: number
  window: number
  topK: number
  blockSize: number
  topBlocks: number
  indexHeads: number
  indexWidth: number
  woGroups: number
  woRank: number
  woDenseM: number
  woFactorizedM: number
  woSavingPct: number
  mhaKvPerToken: number
  archKvPerToken: number
  kvSavingText: string
  ownerLayer: number
  reindexLayer: number
  reuseLayer: number
  candidatePoolSize: number
  steps: BuildStep[]
}

export const SPINE_SCENES: { scene: SceneId; arch: SpineArch; label: string; short: string }[] = [
  { scene: "dense", arch: "mha", label: "标准 MHA", short: "MHA" },
  { scene: "heads", arch: "gqa", label: "GQA 分组", short: "GQA" },
  { scene: "mla", arch: "mla", label: "MLA 低秩", short: "MLA" },
  { scene: "compression", arch: "csa", label: "CSA 压缩稀疏", short: "CSA" },
  { scene: "csa2", arch: "csa2", label: "CSA2 跨层共享", short: "CSA2" },
]

export const ALL_FLOW_SCENES: Record<SceneId, SpineArch> = {
  dense: "mha",
  heads: "gqa",
  mla: "mla",
  compression: "csa",
  csa2: "csa2",
  rope: "rope",
  swa: "swa",
  dsa: "dsa",
  blocks: "blocks",
  delta: "delta",
}

export const DRILLS_FOR_ARCH: Record<SpineArch, { id: DrillId; label: string }[]> = {
  mha: [],
  gqa: [{ id: "grouping", label: "头分组对比" }],
  mla: [{ id: "absorb", label: "矩阵吸收等价" }],
  csa: [
    { id: "compressor", label: "序列重叠压缩器" },
    { id: "indexer", label: "稀疏索引打分" },
  ],
  csa2: [{ id: "crosslayer", label: "跨层共享与候选池" }],
  rope: [{ id: "rope-geom", label: "旋转几何验证" }],
  swa: [{ id: "swa-ring", label: "环形覆写与 Sink" }],
  dsa: [{ id: "indexer", label: "索引打分与 Top-K" }],
  blocks: [{ id: "block-cmp", label: "MSA vs QSA 对比" }],
  delta: [{ id: "delta-decay", label: "GDN vs KDA 衰减" }],
}

export function estimateSpecKvBytes(spec: ArchSpec, contextLen: number): number {
  const bytesPerScalar = 2 // BF16
  if (spec.arch === "mha" || spec.arch === "rope") {
    return 2 * spec.qHeads * spec.headDim * contextLen * bytesPerScalar
  }
  if (spec.arch === "gqa" || spec.arch === "blocks") {
    return 2 * spec.kvHeads * spec.headDim * contextLen * bytesPerScalar
  }
  if (spec.arch === "swa") {
    return 2 * spec.kvHeads * spec.headDim * Math.min(contextLen, spec.window) * bytesPerScalar
  }
  if (spec.arch === "mla" || spec.arch === "dsa") {
    return (spec.kvRank + spec.ropeDim) * contextLen * bytesPerScalar
  }
  if (spec.arch === "csa") {
    const compSlots = Math.ceil(contextLen / Math.max(1, spec.ratio))
    return (compSlots + spec.window) * spec.kvRank * bytesPerScalar
  }
  if (spec.arch === "csa2") {
    const amortizedGlobal = Math.ceil(contextLen / 4)
    return (amortizedGlobal + spec.window) * spec.kvRank * bytesPerScalar
  }
  // GDN / KDA: constant-size recurrent state matrix H * d_k * d_v
  return spec.qHeads * spec.headDim * spec.headDim * bytesPerScalar
}

export function spineArchForScene(scene: SceneId): SpineArch {
  return ALL_FLOW_SCENES[scene]
}

export function isMainSpineScene(scene: SceneId): boolean {
  return SPINE_SCENES.some((s) => s.scene === scene)
}

export function fmtComma(n: number): string {
  return Math.round(n).toLocaleString("en-US")
}

export function buildArchSpec(arch: SpineArch, m: Model, l: Layer, bound: boolean, phase: Phase): ArchSpec {
  const dim = bound
    ? m.dim
    : arch === "csa" || arch === "mla" || arch === "dsa"
      ? 7168
      : arch === "csa2"
        ? 5120
        : 4096
  const qHeads = bound
    ? m.heads
    : arch === "csa" || arch === "mla" || arch === "dsa"
      ? 128
      : arch === "csa2"
        ? 64
        : 32
  const headDim = bound
    ? m.width || 128
    : arch === "csa" || arch === "csa2"
      ? 512
      : arch === "mla" || arch === "dsa"
        ? 192
        : 128
  const vHeadDim = bound ? m.vHead || headDim : arch === "mla" || arch === "dsa" ? 128 : headDim
  const kvHeads =
    arch === "mha" || arch === "rope"
      ? qHeads
      : arch === "gqa" || arch === "swa" || arch === "blocks"
        ? bound && m.kvHeads > 0 && m.kvHeads < qHeads
          ? m.kvHeads
          : Math.max(1, Math.round(qHeads / 4))
        : 1

  const qRank = bound && m.qRank > 0 ? m.qRank : arch === "csa2" ? 1280 : 1536
  const kvRank = bound && m.kvRank > 0 ? m.kvRank : 512
  const ropeDim = bound && m.rope > 0 ? m.rope : 64
  const contentDim = arch === "csa" || arch === "csa2" ? Math.max(64, kvRank - ropeDim) : kvRank

  const ratio =
    arch === "csa"
      ? bound && l.ratio > 1
        ? l.ratio
        : 4
      : arch === "csa2"
        ? bound && l.ratio > 0
          ? l.ratio
          : 1
        : 1
  const window = bound && m.window > 0 ? m.window : 128
  const topK = bound && m.budget > 0 ? m.budget : arch === "csa2" ? 512 : arch === "dsa" ? 2048 : 1024
  const blockSize = bound && m.blockSize && m.blockSize > 0 ? m.blockSize : 64
  const topBlocks = bound && m.budget > 0 ? Math.max(4, Math.round(m.budget / blockSize)) : 16
  const indexHeads = bound && m.indexHeads > 0 ? m.indexHeads : 64
  const indexWidth = bound && m.indexWidth > 0 ? m.indexWidth : 128

  const woGroups = bound && m.flash ? m.flash.groups : arch === "csa" ? 16 : 8
  const woRank = bound && m.flash ? m.flash.rank : 1024
  const totalOutDim =
    arch === "csa" || arch === "csa2" ? qHeads * (bound ? m.vHead || kvRank : 512) : qHeads * vHeadDim
  const woDenseParams = totalOutDim * dim
  const woFactorizedParams = woGroups * (totalOutDim / woGroups) * woRank + woGroups * woRank * dim
  const woDenseM = woDenseParams / 1e6
  const woFactorizedM = woFactorizedParams / 1e6
  const woSavingPct =
    woDenseParams > 0 ? Math.max(0, Math.round((1 - woFactorizedParams / woDenseParams) * 100)) : 0

  const mhaKvPerToken = 2 * qHeads * headDim
  const archKvPerToken =
    arch === "mha" || arch === "rope"
      ? mhaKvPerToken
      : arch === "gqa" || arch === "swa" || arch === "blocks"
        ? 2 * kvHeads * headDim
        : arch === "mla" || arch === "dsa"
          ? kvRank + ropeDim
          : arch === "csa"
            ? Math.round(kvRank / Math.max(1, ratio))
            : arch === "csa2"
              ? Math.round(kvRank / 4)
              : headDim

  const ratioSaved = mhaKvPerToken / Math.max(1, archKvPerToken)
  const kvSavingText =
    arch === "mha"
      ? "标准基线"
      : arch === "gqa"
        ? `KV 缩减 ${Math.round((1 - kvHeads / qHeads) * 100)}%（${Math.round(qHeads / kvHeads)}:1 分组）`
        : arch === "mla" || arch === "dsa"
          ? `每词 ${kvRank}+${ropeDim} 维（较 MHA 省 ${ratioSaved.toFixed(1)} 倍）`
          : arch === "csa"
            ? `${ratio} 倍压缩与共享 KV（每词均摊约 ${archKvPerToken} 维）`
            : arch === "csa2"
              ? "跨层复用 KV 与层级候选池（全局 KV 再降约 4 倍）"
              : arch === "swa"
                ? `定长环形缓存（上限固定 ${window} 词）`
                : arch === "delta"
                  ? "定长递归状态矩阵（显存 O(1) 不随上下文增长）"
                  : "块级稀疏读取，大幅降低长上下文访存"

  const ownerLayer = bound && l.kv !== null ? l.kv : bound && m.candidate ? m.candidate.source : 20
  const reindexLayer =
    bound && l.selection !== null && l.selection !== ownerLayer
      ? l.selection
      : bound && l.candidates !== null
        ? l.index
        : ownerLayer + 4
  const reuseLayer = bound && l.kv !== null && l.selection !== null ? l.index : reindexLayer + 2
  const candidatePoolSize = bound && m.candidate ? m.candidate.size * m.candidate.blocks : 16384

  const isPrefill = phase === "prefill"

  const stepsByArch: Record<SpineArch, BuildStep[]> = {
    mha: [
      {
        id: "proj",
        label: "1. 输入与 QKV 投影",
        caption: isPrefill
          ? "并行输入整段序列 N 个词元，经三组独立投影矩阵生成全序列 Q、K、V"
          : "当前生成步输入单个词元，经三组独立投影矩阵生成本步 q、k、v",
        formulaTex: isPrefill ? "Q=HW^Q,\\; K=HW^K,\\; V=HW^V" : "q_t=h_tW^Q,\\; k_t=h_tW^K,\\; v_t=h_tW^V",
      },
      {
        id: "cache",
        label: "2. 独立 Key / Value 缓存",
        caption: isPrefill
          ? "整段 K、V 批量写入各自缓存块，显存占用随序列长度线性增长"
          : "本步 k、v 追加到各自 KV Cache 尾部，解码读取带宽随上下文线性增长",
        formulaTex: `\\text{KV}_{\\text{tok}} = 2 \\cdot ${qHeads} \\cdot ${headDim}`,
      },
      {
        id: "score",
        label: "3. 点积打分与 Softmax",
        caption: isPrefill
          ? "并行计算因果下三角点积分数，经缩放与 Softmax 得注意力概率矩阵"
          : "本步查询与全部历史 Key 点积缩放，经 Softmax 得到当前词的注意力权重",
        formulaTex: isPrefill
          ? "A = \\operatorname{softmax}\\!\\left(\\tfrac{QK^\\top}{\\sqrt{d_k}} + M\\right)"
          : "a_t = \\operatorname{softmax}\\!\\left(\\tfrac{q_t K_{\\le t}^\\top}{\\sqrt{d_k}}\\right)",
      },
      {
        id: "out",
        label: "4. 加权聚合与输出投影",
        caption: isPrefill
          ? "按权重聚合 Value，多头拼接经输出矩阵写回残差流，完成本层并行前向"
          : "按权重读出 Value 并经输出投影写回残差流，随后预测下一词进入自回归闭环",
        formulaTex: isPrefill
          ? "U = \\operatorname{Concat}(A_h V_h) W^O"
          : "u_t = \\operatorname{Concat}(a_{t,h} V_{\\le t,h}) W^O",
      },
    ],
    gqa: [
      {
        id: "proj",
        label: "1. 多 Q 与少 KV 投影",
        caption: `保留 ${qHeads} 个独立查询头，将 K、V 投影头数压缩至 ${kvHeads} 组`,
        formulaTex: `H_q=${qHeads},\\; H_{kv}=${kvHeads},\\; g=\\lfloor h / ${Math.max(1, Math.round(qHeads / kvHeads))}\\rfloor`,
      },
      {
        id: "cache",
        label: "2. 分组共享 KV 缓存",
        caption: `每 ${Math.max(1, Math.round(qHeads / kvHeads))} 个查询头共用 1 份 KV 缓存，直接砍掉 ${Math.round((1 - kvHeads / qHeads) * 100)}% 显存与读宽`,
        formulaTex: `\\text{KV}_{\\text{tok}} = 2 \\cdot ${kvHeads} \\cdot ${headDim}`,
      },
      {
        id: "score",
        label: "3. 分组打分与 Softmax",
        caption: "同组查询头虽读同一份 Key，但各自独立打分，仍可关注不同历史词元",
        formulaTex:
          "a^{(h)} = \\operatorname{softmax}\\!\\left(\\tfrac{q^{(h)} (K^{(g)})^\\top}{\\sqrt{d_k}}\\right)",
      },
      {
        id: "out",
        label: "4. 多头拼接与输出",
        caption: isPrefill
          ? "按各头权重聚合共享 Value，多头拼接经输出矩阵写回主干"
          : "按各头权重读出共享 Value，拼接投影后进入下一词自回归生成",
        formulaTex: "u_t = \\operatorname{Concat}_h\\!\\left(a^{(h)} V^{(g)}\\right) W^O",
      },
    ],
    mla: [
      {
        id: "proj",
        label: "1. 低秩下投影",
        caption: `先将输入压缩到低秩潜空间（KV 潜变量仅 ${kvRank} 维，独立 RoPE 仅 ${ropeDim} 维）`,
        formulaTex: "c_t^{KV}=h_tW^{DKV},\\; k_t^R=\\operatorname{RoPE}(h_tW^{KR})",
      },
      {
        id: "cache",
        label: "2. 共享潜变量缓存",
        caption: `彻底合并 Key 与 Value 缓存，每个词元仅持久保存 1 条 ${kvRank}+${ropeDim} 维潜向量`,
        formulaTex: `\\text{Cache}_{\\text{tok}} = ${kvRank} + ${ropeDim}`,
      },
      {
        id: "absorb",
        label: isPrefill ? "3. 并行展开上投影" : "3. 解码矩阵吸收",
        caption: isPrefill
          ? "Prefill 计算密集：批量上投影还原多头 K/V，充分利用矩阵算力"
          : "Decode 访存受限：将上投影吸收到查询侧，直读紧凑潜变量而不展开多头 K",
        formulaTex: isPrefill
          ? "K^C = C^{KV} W^{UK},\\; V^C = C^{KV} W^{UV}"
          : "\\tilde{q}_t^C = q_t^C (W^{UK})^\\top",
      },
      {
        id: "score",
        label: "4. 内容与位置联合打分",
        caption: "内容潜空间分数与解耦 RoPE 位置分数相加，经 Softmax 归一化",
        formulaTex: "s_t = \\tfrac{\\tilde{q}_t^C (C^{KV})^\\top + q_t^R (K^R)^\\top}{\\sqrt{d_h^C + d_h^R}}",
      },
      {
        id: "out",
        label: "5. 潜空间聚合与输出",
        caption: "先在低秩潜空间完成加权聚合，最后一次性恢复值空间并投影回残差流",
        formulaTex: "u_t = \\operatorname{Concat}_h\\!\\left((a_{t,h} C^{KV}) W^{UV}_h\\right) W^O",
      },
    ],
    csa: [
      {
        id: "proj",
        label: "1. 低秩查询与共享 KV",
        caption: `查询走低秩双投影（${qHeads} 头），KV 经共享矩阵压缩为单条 ${kvRank} 维向量`,
        formulaTex: `q_t = \\operatorname{RoPE}(h_t W_{q,a} W_{q,b}),\\; c_t = h_t W_{kv}`,
      },
      {
        id: "compress",
        label: `2. ${ratio} 倍序列重叠压缩`,
        caption: `序列压缩器每 ${ratio} 个历史词元门控融合为 1 条长程槽，大幅压缩缓存条目数`,
        formulaTex: `\\bar{c}_m = \\sum_{i \\in \\Omega_m} \\alpha_{m,i} \\odot c_i\\; (\\text{步长 } ${ratio})`,
      },
      {
        id: "indexer",
        label: "3. 稀疏索引挑 Top-K",
        caption: `独立轻量索引器扫描压缩缓存，只挑出最相关的 Top-${topK} 条长程槽位`,
        formulaTex: `I_t = \\operatorname{TopK}_{${topK}}\\Big(\\sum_r w_r \\operatorname{ReLU}(q^I_r \\cdot k^I_m)\\Big)`,
      },
      {
        id: "window",
        label: "4. 拼接近距滑窗 KV",
        caption: `最近 ${window} 个词元保持无损滑窗，与 Top-${topK} 压缩槽拼接为定长视图`,
        formulaTex: `S_t = \\bar{C}[I_t] \\;\\Vert\\; C_{[t-${window}+1 : t]}`,
      },
      {
        id: "score",
        label: "5. 定长打分与 Softmax",
        caption: `无论上下文多长，主注意力单步仅对 ${topK + window} 个条目打分，复杂度彻底封顶`,
        formulaTex: `|S_t| \\le ${topK} + ${window},\\; a_t = \\operatorname{softmax}(q_t S_t^\\top / \\sqrt{d},\\, b_{\\text{sink}})`,
      },
      {
        id: "out",
        label: "6. 分组低秩输出与闭环",
        caption: `加权聚合后经分组低秩输出投影（参数量直降 ${woSavingPct}%），写回残差流`,
        formulaTex: `u_t = \\operatorname{Concat}_g\\!\\left(O_{t,g} W^O_{a,g}\\right) W^O_b`,
      },
    ],
    csa2: [
      {
        id: "proj",
        label: "1. 源层写入共享 KV",
        caption: `仅源层 L${ownerLayer} 维护全局长程 KV 池，下游解码层只读共享，不再重复存 KV`,
        formulaTex: `C_{\\text{shared}} = C^{(L_{${ownerLayer}})}\\; \\longrightarrow \\; L_{${reindexLayer}}, L_{${reuseLayer}}`,
      },
      {
        id: "pool",
        label: "2. 发布块级候选池",
        caption: `源层全量索引后按块取最大分，发布至多 ${fmtComma(candidatePoolSize)} 槽位候选池供下游筛选`,
        formulaTex: `P = \\operatorname{BlockMax}(s^{(L_{${ownerLayer}})}),\\; |P| \\le ${candidatePoolSize}`,
      },
      {
        id: "reindex",
        label: "3. 层级重筛与零索引复用",
        caption: `L${reindexLayer} 仅在候选池内重排 Top-${topK}；L${reuseLayer} 跳过索引直接继承选中槽位`,
        formulaTex: `I^{(L_{${reindexLayer}})} = \\operatorname{TopK}_{${topK}}(P),\\; I^{(L_{${reuseLayer}})} = I^{(L_{${reindexLayer}})}`,
      },
      {
        id: "window",
        label: "4. 拼接本层私有滑窗",
        caption: `每层保留各自近距滑窗（W=${window}）与可学习 Sink，与共享长程槽联合归一化`,
        formulaTex: `S^{(l)}_t = C_{\\text{shared}}[I^{(l)}] \\;\\Vert\\; C^{(l)}_{\\text{SWA}(${window})}`,
      },
      {
        id: "score",
        label: "5. 本层独立 Q 打分",
        caption: "即使多层共享同一份 KV 与 Top-K，每层独立主查询仍能算出截然不同的注意力分布",
        formulaTex:
          "a^{(l)}_t = \\operatorname{softmax}\\!\\left(\\tfrac{q^{(l)}_t (S^{(l)}_t)^\\top}{\\sqrt{d}},\\, b^{(l)}_{\\text{sink}}\\right)",
      },
      {
        id: "out",
        label: "6. 逆旋转、低秩输出与闭环",
        caption: "输出施加逆旋转还原坐标系，经分组低秩输出矩阵投影写回残差流",
        formulaTex: "u^{(l)}_t = \\big(R_t^{-1}(a^{(l)}_t S^{(l)}_t)\\big) W^O_a W^O_b",
      },
    ],
    rope: [
      {
        id: "proj",
        label: "1. 投影生成 Q / K / V",
        caption: "输入先经标准线性投影得到内容向量 Q、K、V；RoPE 仅作用于 Q 与 K，不旋转 V",
        formulaTex: "q_m = x_m W^Q,\\; k_n = x_n W^K,\\; v_n = x_n W^V",
      },
      {
        id: "rotate",
        label: "2. 按位置做多频旋转",
        caption: "将头维度两两配对为多个二维平面，按绝对位置 m、n 乘以不同角频率的旋转矩阵",
        formulaTex: "\\tilde{q}_m = R_{\\Theta,m}\\, q_m,\\; \\tilde{k}_n = R_{\\Theta,n}\\, k_n",
      },
      {
        id: "relative",
        label: "3. 点积自然化为相对位移",
        caption: "旋转矩阵满足正交性，Q 与 K 点积时绝对位置相消，分数严格只依赖相对距离 n - m",
        formulaTex: "\\langle R_m q_m, R_n k_n \\rangle = q_m^\\top R_{n-m} k_n",
      },
      {
        id: "variants",
        label: "4. MLA 解耦与 V4 逆旋转",
        caption: "MLA 将 RoPE 拆出独立 64 维以保护矩阵吸收；V4 共享 KV 需在输出前乘逆旋转还原坐标系",
        formulaTex: "o_t = R_t^{-1}\\sum_i a_{t,i} \\tilde{v}_i",
      },
    ],
    swa: [
      {
        id: "proj",
        label: "1. 常规 Q / K / V 投影",
        caption: `前端投影与 GQA 一致（${qHeads} Q / ${kvHeads} KV），优化完全发生在缓存组织与掩码范围`,
        formulaTex: `q_t = h_t W^Q,\\; k_t = h_t W^K,\\; v_t = h_t W^V`,
      },
      {
        id: "ring",
        label: "2. 定长 Ring Buffer 覆写",
        caption: `KV 缓存固定为 W=${window} 槽环形数组，新词元覆盖最旧槽位，显存彻底封顶`,
        formulaTex: `\\text{slot}(t) = t \\bmod ${window},\\; \\text{Mem} = O(W)`,
      },
      {
        id: "sink",
        label: "3. 窗口打分与 Attention Sink",
        caption: "将可学习 Sink 标量拼入 Softmax 分母吸收多余概率质量，避免滑出句首后分布崩溃",
        formulaTex: `a_{t,i} = \\frac{e^{s_{t,i}}}{e^{b_{\\text{sink}}} + \\sum_{j=t-W+1}^{t} e^{s_{t,j}}}`,
      },
      {
        id: "out",
        label: "4. 仅聚合窗口 Value 与输出",
        caption: "Sink 不贡献任何 Value 向量，输出仅由局部窗口加权聚合后写回残差流",
        formulaTex: "u_t = \\operatorname{Concat}_h\\!\\left(\\sum_{i=t-W+1}^{t} a_{t,i} v_i\\right) W^O",
      },
    ],
    dsa: [
      {
        id: "proj",
        label: "1. 主干与索引双路投影",
        caption: `在 MLA 共享潜变量缓存旁，单独投影出低维轻量索引向量（${indexHeads} 索引头）`,
        formulaTex: `c_t^{KV}=h_tW^{DKV},\\; q_t^I=h_tW^{IQ},\\; k_t^I=h_tW^{IK}`,
      },
      {
        id: "index",
        label: "2. Lightning Indexer 全量粗筛",
        caption: `轻量索引头经 ReLU 激活与头加权求和，快速给全部历史位置打分并选出 Top-${topK}`,
        formulaTex: `I_{t,j} = \\sum_{r=1}^{${indexHeads}} w_r \\operatorname{ReLU}(q^I_{t,r} \\cdot k^I_j),\\; \\Omega_t = \\operatorname{TopK}_{${topK}}(I_t)`,
      },
      {
        id: "gather",
        label: "3. 按索引稀疏读取潜变量",
        caption: `主注意力只按 Top-${topK} 索引从共享 KV 潜变量缓存中稀疏读取，跳过其余历史位置`,
        formulaTex: `C_{\\text{sel}} = C^{KV}[\\Omega_t],\\; |\\Omega_t| \\le ${topK}`,
      },
      {
        id: "out",
        label: "4. 稀疏主注意力与输出",
        caption: "多个主查询头共享同一套 Top-K 索引，但各自独立计算 Softmax 权重与输出投影",
        formulaTex: "u_t = \\operatorname{Attn}\\!\\left(q_t, C^{KV}[\\Omega_t]\\right) W^O",
      },
    ],
    blocks: [
      {
        id: "partition",
        label: "1. KV 按固定块切分",
        caption: `将长历史 KV 划分为每块 ${blockSize} 词元的连续块，为块级粗筛建立粗粒度索引`,
        formulaTex: `B_m = [m \\cdot ${blockSize},\\; (m+1)${blockSize} - 1]`,
      },
      {
        id: "coarse",
        label: "2. 块级代表打分与粗筛",
        caption: `MSA 取块内最大分、QSA 用压缩块键打分，选出最相关的 Top-${topBlocks} 历史块`,
        formulaTex: `B_{\\text{sel}} = \\operatorname{TopK}_{${topBlocks}}\\big(s_{\\text{block}}(q_t, B_m)\\big)`,
      },
      {
        id: "gather",
        label: "3. 加载命中块全部词元",
        caption: `将命中块与近距局部窗口拼接，主注意力只读取选定块内词元，大幅减少 HBM 搬运`,
        formulaTex: `I_t = \\bigcup_{m \\in B_{\\text{sel}}} B_m \\;\\cup\\; \\text{Window}_t`,
      },
      {
        id: "out",
        label: "4. 细粒度打分与输出",
        caption: "在筛选后的稀疏词元集合上完成精确 Softmax 聚合，经输出投影写回残差流",
        formulaTex:
          "u_t = \\operatorname{softmax}\\!\\left(\\tfrac{q_t K[I_t]^\\top}{\\sqrt{d_k}}\\right) V[I_t] W^O",
      },
    ],
    delta: [
      {
        id: "proj",
        label: "1. 短卷积与门控投影",
        caption: "输入先经因果短卷积混合局部邻域，再投影出 q、k、v、遗忘门 α 与写入步长 β",
        formulaTex: "q_t, k_t, v_t = \\operatorname{SiLU}(\\operatorname{Conv1d}(x_t)) W_{qkv}",
      },
      {
        id: "decay",
        label: "2. 定长状态矩阵衰减",
        caption: "不再保存线性增长的历史 KV，而是维护固定维度的状态矩阵，每步按遗忘门衰减旧记忆",
        formulaTex: "\\hat{S}_t = \\alpha_t \\odot S_{t-1}\\;\\; (S_t \\in \\mathbb{R}^{d_k \\times d_v})",
      },
      {
        id: "delta",
        label: "3. Delta 擦除与增量写入",
        caption: "先用当前键读出状态中的旧值并计算预测误差，再按写入步长精准擦写更新当前状态",
        formulaTex: "S_t = \\hat{S}_t + \\beta_t\\, k_t (v_t - \\hat{S}_t^\\top k_t)^\\top",
      },
      {
        id: "out",
        label: "4. 状态查询、门控与输出",
        caption: "用当前查询直接从状态矩阵读出结果，经输出门控与线性投影写回残差流，显存恒定",
        formulaTex: "u_t = \\big(\\operatorname{Norm}(S_t^\\top q_t) \\odot g_t\\big) W^O",
      },
    ],
  }

  const metaByArch: Record<
    SpineArch,
    { title: string; subtitle: string; supportsPhase: boolean; badges: ArchSpec["badges"] }
  > = {
    mha: {
      title: "标准多头注意力 · MHA",
      subtitle: "架构基线：每头独享完整 Key / Value 缓存，缓存随上下文长度线性膨胀",
      supportsPhase: true,
      badges: [{ text: `${qHeads} Q / ${qHeads} KV 头`, tone: "blue" }],
    },
    gqa: {
      title: "分组查询注意力 · GQA",
      subtitle: "头维度瘦身：保留独立查询视角，多个 Q 头共享同一组 KV 缓存",
      supportsPhase: true,
      badges: [
        { text: `${qHeads} Q / ${kvHeads} KV`, tone: "teal" },
        { text: `KV 显存 -${Math.round((1 - kvHeads / qHeads) * 100)}%`, tone: "blue" },
      ],
    },
    mla: {
      title: "多头潜变量注意力 · MLA",
      subtitle: "通道维度瘦身：将 K/V 合并压缩为单条低秩潜变量，解码时吸收上投影矩阵",
      supportsPhase: true,
      badges: [
        { text: `潜变量 ${kvRank}+${ropeDim}`, tone: "teal" },
        { text: isPrefill ? "Prefill · 并行展开" : "Decode · 矩阵吸收", tone: "orange" },
      ],
    },
    csa: {
      title: "压缩稀疏注意力 · CSA",
      subtitle: "序列与选择双瘦身：重叠压缩长程缓存 + 轻量索引挑 Top-K + 无损近距滑窗",
      supportsPhase: true,
      badges: [
        { text: `${ratio} 倍重叠压缩`, tone: "teal" },
        { text: `Top-${topK} + 滑窗 ${window}`, tone: "orange" },
      ],
    },
    csa2: {
      title: "跨层压缩稀疏注意力 · CSA2",
      subtitle: "跨层维度瘦身：源层写一次全局 KV + 块级候选池重筛 + 下游零索引复用",
      supportsPhase: true,
      badges: [
        { text: `L${ownerLayer} / L${reindexLayer} / L${reuseLayer}`, tone: "teal" },
        { text: `候选池 ${fmtComma(candidatePoolSize)}`, tone: "orange" },
      ],
    },
    rope: {
      title: "旋转位置编码 · RoPE",
      subtitle: "通过二维平面正交旋转为 Q / K 注入位置，使点积天然只依赖相对距离",
      supportsPhase: false,
      badges: [
        { text: `旋转维 ${ropeDim}`, tone: "blue" },
        { text: "相对位移不变性", tone: "orange" },
      ],
    },
    swa: {
      title: "滑动窗口注意力 · SWA",
      subtitle: "窗口维度瘦身：用定长环形缓冲锁定显存上限，辅以可学习 Sink 稳定分布",
      supportsPhase: true,
      badges: [
        { text: `定长滑窗 W = ${window}`, tone: "teal" },
        { text: "Attention Sink", tone: "orange" },
      ],
    },
    dsa: {
      title: "动态稀疏注意力 · DSA",
      subtitle: "选择维度瘦身：独立轻量索引器打分挑 Top-K，主 MLA 只读取命中潜变量",
      supportsPhase: true,
      badges: [
        { text: `${indexHeads} 索引头 · Top-${topK}`, tone: "orange" },
        { text: `MLA 潜变量 ${kvRank}+${ropeDim}`, tone: "teal" },
      ],
    },
    blocks: {
      title: "块级稀疏注意力 · MSA / QSA",
      subtitle: "分块粗筛瘦身：以固定块为粒度先行粗筛，仅将命中块载入细粒度注意力计算",
      supportsPhase: true,
      badges: [
        { text: `块大小 ${blockSize} · 选 ${topBlocks} 块`, tone: "orange" },
        { text: "MSA / QSA 块索引", tone: "blue" },
      ],
    },
    delta: {
      title: "门控线性递归 · GDN / KDA",
      subtitle: "固定状态路线：用遗忘衰减与 Delta 擦写维护定长状态矩阵，彻底摆脱线性 KV 增长",
      supportsPhase: true,
      badges: [
        { text: `定长状态 ${headDim}×${headDim}`, tone: "teal" },
        { text: "显存 O(1)", tone: "orange" },
      ],
    },
  }

  return {
    arch,
    ...metaByArch[arch],
    dim,
    qHeads,
    kvHeads,
    headDim,
    vHeadDim,
    qRank,
    kvRank,
    ropeDim,
    contentDim,
    ratio,
    window,
    topK,
    blockSize,
    topBlocks,
    indexHeads,
    indexWidth,
    woGroups,
    woRank,
    woDenseM,
    woFactorizedM,
    woSavingPct,
    mhaKvPerToken,
    archKvPerToken,
    kvSavingText,
    ownerLayer,
    reindexLayer,
    reuseLayer,
    candidatePoolSize,
    steps: stepsByArch[arch],
  }
}
