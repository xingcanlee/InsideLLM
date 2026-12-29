import { attentionPlan } from "../../../domain/mechanisms/attention"
import { cedSection, sharing } from "../../../domain/mechanisms/flash"
import { inLoop, type Layer, type Model, type Phase } from "../../../domain/model"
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
  // Ordered by preference. A particular layer can lack the operator shown in the general flow.
  opIds: string[]
  // A reused result may only have a producer in the owning layer.
  sourceLayer?: number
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
  loopWindow: number
  indexSource: number | null
  indexPool: boolean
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
  ownsLongKV: boolean
  cedDecoder: boolean
  ownerLayer: number
  reindexLayer: number | null
  reuseLayer: number | null
  hca: boolean
  qsa: boolean
  noPE: boolean
  keyWidth: number
  stateHeads: number
  convKernel: number
  swaShared: boolean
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
    return spec.qHeads * (spec.headDim + spec.vHeadDim) * contextLen * bytesPerScalar
  }
  if (spec.arch === "gqa" || spec.arch === "blocks") {
    return spec.kvHeads * (spec.headDim + spec.vHeadDim) * contextLen * bytesPerScalar
  }
  if (spec.arch === "swa") {
    return spec.archKvPerToken * Math.min(contextLen, spec.window) * bytesPerScalar
  }
  if (spec.arch === "mla" || spec.arch === "dsa") {
    return spec.archKvPerToken * (contextLen + Math.min(contextLen, spec.loopWindow)) * bytesPerScalar
  }
  if (spec.arch === "csa" || spec.arch === "csa2") {
    const completed = spec.ownsLongKV ? Math.floor(contextLen / spec.ratio) : 0
    return (completed + Math.min(contextLen, spec.window)) * spec.kvRank * bytesPerScalar
  }
  const state = spec.stateHeads * spec.headDim * spec.vHeadDim
  const history = (spec.convKernel - 1) * (2 * spec.qHeads * spec.headDim + spec.stateHeads * spec.vHeadDim)
  return (state + history) * bytesPerScalar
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
  const plan = attentionPlan(m, l)
  const share = sharing(m, l)
  const loopWindow = bound && arch === "dsa" && inLoop(m, l) ? m.loop!.window : 0
  const indexSource = bound && share.reuseTopK ? share.index : null
  const hca = bound && l.attention === "HCA"
  const qsa = bound && l.attention === "QSA"
  const linear = bound && arch === "delta" ? m.linear : undefined
  const noPE = bound && plan.noPE
  const swaShared = bound && arch === "swa" && (plan.gatedMLA || m.kvHeads === 1)
  const dim = bound
    ? m.dim
    : arch === "csa" || arch === "mla" || arch === "dsa"
      ? 7168
      : arch === "csa2"
        ? 5120
        : 4096
  const qHeads = bound
    ? (linear?.keys ?? plan.heads)
    : arch === "csa" || arch === "mla" || arch === "dsa"
      ? 128
      : arch === "csa2"
        ? 64
        : 32
  const headDim = bound
    ? (linear?.kWidth ?? m.width)
    : arch === "csa" || arch === "csa2"
      ? 512
      : arch === "mla" || arch === "dsa"
        ? 192
        : 128
  const stateHeads = linear?.values ?? qHeads
  const convKernel = linear?.kernel ?? 4
  const vHeadDim = bound
    ? (linear?.vWidth ?? (m.vHead || headDim))
    : arch === "mla" || arch === "dsa"
      ? 128
      : headDim
  const kvHeads =
    swaShared && plan.gatedMLA
      ? qHeads
      : arch === "mha" || arch === "rope"
        ? qHeads
        : arch === "gqa" || arch === "swa" || arch === "blocks"
          ? bound
            ? m.kvHeads
            : Math.max(1, Math.round(qHeads / 4))
          : 1

  const qRank = bound ? m.qRank : arch === "csa2" ? 1280 : 1536
  const kvRank = bound ? (arch === "csa" || arch === "csa2" ? m.width : m.kvRank) : 512
  const ropeDim = bound ? m.rope : 64
  const keyWidth = bound ? plan.keyWidth : ropeDim
  const contentDim = arch === "csa" || arch === "csa2" ? kvRank - ropeDim : kvRank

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
  const blockSize = bound ? (m.blockSize ?? 0) : 64
  const window = bound ? (arch === "blocks" ? blockSize - (qsa ? 1 : 0) : m.window) : 128
  const topK = bound ? (hca ? 0 : m.budget) : arch === "csa2" ? 512 : arch === "dsa" ? 2048 : 1024
  const topBlocks = bound ? (plan.blocks ?? 0) : 16
  const indexHeads = bound ? m.indexHeads : 64
  const indexWidth = bound ? m.indexWidth : 128

  const woGroups = bound ? (m.spec.outputGroups ?? m.flash?.groups ?? 0) : arch === "csa" ? 16 : 8
  const woRank = bound ? (m.spec.outputRank ?? m.flash?.rank ?? 0) : 1024
  const totalOutDim = qHeads * vHeadDim
  const woDenseParams = totalOutDim * dim
  const woFactorizedParams = (totalOutDim + woGroups * dim) * woRank
  const woDenseM = woDenseParams / 1e6
  const woFactorizedM = woFactorizedParams / 1e6
  const woSavingPct =
    woDenseParams > 0 && woFactorizedParams > 0
      ? Math.max(0, Math.round((1 - woFactorizedParams / woDenseParams) * 100))
      : 0

  const mhaKvPerToken = qHeads * (headDim + vHeadDim)
  const archKvPerToken =
    arch === "mha" || arch === "rope"
      ? mhaKvPerToken
      : swaShared
        ? plan.gatedMLA
          ? kvRank + keyWidth
          : headDim
        : arch === "gqa" || arch === "swa" || arch === "blocks"
          ? kvHeads * (headDim + vHeadDim)
          : arch === "mla" || arch === "dsa"
            ? kvRank + keyWidth
            : arch === "csa"
              ? Math.round(kvRank / Math.max(1, ratio))
              : arch === "csa2"
                ? bound
                  ? share.producer
                    ? kvRank / ratio
                    : 0
                  : kvRank / ratio
                : headDim

  const ratioSaved = mhaKvPerToken / Math.max(1, archKvPerToken)
  const kvSavingText =
    arch === "mha"
      ? "标准基线"
      : arch === "gqa"
        ? `KV 缩减 ${Math.round((1 - kvHeads / qHeads) * 100)}%（${Math.round(qHeads / kvHeads)}:1 分组）`
        : arch === "mla" || arch === "dsa"
          ? `每 Token ${kvRank}+${keyWidth} 维（较 MHA 省 ${ratioSaved.toFixed(1)} 倍）`
          : arch === "csa"
            ? `${ratio} 倍压缩与共享 KV（每 Token 均摊约 ${archKvPerToken} 维）`
            : arch === "csa2"
              ? "同组共享全局 KV，局部滑窗按层独立保存"
              : arch === "swa"
                ? `定长 Ring Buffer（上限 ${window} Token）`
                : arch === "delta"
                  ? "定长循环状态矩阵（显存 O(1) 不随上下文增长）"
                  : "块级稀疏读取，降低长上下文访存"

  // Follow the selected layer's KV and Top-K references. Only a publishing
  // source needs a representative downstream chain for the drill-down.
  const cedDecoder = bound && arch === "csa2" && !!cedSection(m, l)?.decoder
  const ownerLayer = bound ? (share.kv ?? l.index) : 20
  const reindexLayer = !bound
    ? 24
    : share.publishes
      ? (m.layers.find((t) => t.kv === l.index && t.candidates === l.index && t.selection === t.index)
          ?.index ?? null)
      : l.candidates !== null
        ? l.selection
        : null
  const indexLayer = reindexLayer ?? ownerLayer
  const reuseLayer = !bound
    ? 26
    : share.reuseTopK
      ? l.index
      : (m.layers.find((t) => t.index > indexLayer && t.kv === ownerLayer && t.selection === indexLayer)
          ?.index ?? null)
  const candidatePoolSize = !bound
    ? 16384
    : reindexLayer !== null && m.candidate
      ? m.candidate.size * m.candidate.blocks
      : 0

  const isPrefill = phase === "prefill"

  const stepsByArch: Record<SpineArch, BuildStep[]> = {
    mha: [
      {
        id: "proj",
        opIds: ["Qproj", "Kproj", "v", "norm"],
        label: "1. 输入与 QKV 投影",
        caption: isPrefill
          ? "每条序列并行输入 N 个 Token。投影后分头，按 [Batch, 头数, seq_len, head_dim] 排列"
          : "每条序列输入 1 个 Token。投影后分头，按 [Batch, 头数, seq_len, head_dim] 排列",
        formulaTex: isPrefill
          ? "X=\\operatorname{split}(HW^X),\\quad X\\in\\{Q,K,V\\}"
          : "X=\\operatorname{split}(h_t W^X),\\quad X\\in\\{Q,K,V\\}",
      },
      {
        id: "cache",
        opIds: ["kv"],
        label: "2. 独立 Key / Value 缓存",
        caption: isPrefill
          ? "整段 K、V 写入缓存。每个样本、每个头各有 N 个位置"
          : "在已有 N−1 个位置后追加本步 k、v，缓存长度达到 N",
        formulaTex: "\\#\\mathrm{KV} = B N H_q (d_k + d_v)",
      },
      {
        id: "score",
        opIds: ["attn-score", "softmax", "Qnorm", "Knorm", "q"],
        label: "3. 点积打分与 Softmax",
        caption: isPrefill
          ? "并行计算因果下三角点积分数，经缩放与 Softmax 得注意力概率矩阵"
          : "本步 Q 与全部历史 K 点积缩放，经 Softmax 得到当前 Token 的注意力权重",
        formulaTex: isPrefill
          ? "A = \\operatorname{softmax}\\!\\left(\\tfrac{QK^\\top}{\\sqrt{d_k}} + M\\right)"
          : "a_t = \\operatorname{softmax}\\!\\left(\\tfrac{q_t K_{\\le t}^\\top}{\\sqrt{d_k}}\\right)",
      },
      {
        id: "out",
        opIds: ["out", "reduce", "output-gate", "gate"],
        label: "4. 加权聚合与输出投影",
        caption: isPrefill
          ? "按权重聚合 Value，多头拼接经输出矩阵写回残差流，完成本层并行前向"
          : "按权重聚合 Value 并经输出投影写回残差流，随后预测下一个 Token",
        formulaTex: isPrefill
          ? "U = \\operatorname{Concat}(A_h V_h) W^O"
          : "u_t = \\operatorname{Concat}(a_{t,h} V_{\\le t,h}) W^O",
      },
    ],
    gqa: [
      {
        id: "proj",
        opIds: ["Qproj", "Kproj", "v", "norm"],
        label: "1. QKV 分组投影",
        caption: `保留 ${qHeads} 个独立 Q 头，将 K、V 投影头数压缩至 ${kvHeads} 组`,
        formulaTex: "g(i)=\\lfloor i / (H_q/H_{kv})\\rfloor",
      },
      {
        id: "cache",
        opIds: ["kv"],
        label: "2. 分组共享 KV 缓存",
        caption: `每 ${Math.max(1, Math.round(qHeads / kvHeads))} 个 Q 头共用 1 份 KV 缓存，较相同 head_dim 的 MHA 节省 ${Math.round((1 - kvHeads / qHeads) * 100)}% KV 缓存`,
        formulaTex: "\\#\\mathrm{KV} = B N H_{kv} (d_k + d_v)",
      },
      {
        id: "score",
        opIds: ["attn-score", "softmax", "Qnorm", "Knorm", "q"],
        label: "3. 分组打分与 Softmax",
        caption: "同组 Q 头虽读同一份 Key，但各自独立打分，仍可关注不同历史 Token",
        formulaTex: isPrefill
          ? "A_i = \\operatorname{softmax}\\!\\left(\\tfrac{Q_i K_{g(i)}^\\top}{\\sqrt{d_k}}+M\\right)"
          : "a_{t,i} = \\operatorname{softmax}\\!\\left(\\tfrac{q_{t,i} K_{g(i)}^\\top}{\\sqrt{d_k}}\\right)",
      },
      {
        id: "out",
        opIds: ["out", "reduce", "output-gate", "gate"],
        label: "4. 多头拼接与输出",
        caption: isPrefill
          ? "按各头权重聚合共享 Value，多头拼接经输出矩阵写回主干"
          : "按各头权重聚合共享 Value，拼接投影后生成下一个 Token",
        formulaTex: isPrefill
          ? "U=\\operatorname{Concat}_i(A_i V_{g(i)})W^O"
          : "u_t=\\operatorname{Concat}_i(a_{t,i}V_{g(i)})W^O",
      },
    ],
    mla: [
      {
        id: "proj",
        opIds: ["latent", "norm"],
        label: "1. 低秩下投影",
        caption: noPE
          ? `KV Latent ${kvRank} 维，另有 ${keyWidth} 维共享 Key，Q 和 K 均不做旋转。`
          : `先将输入压缩到低秩 Latent 空间（KV Latent 仅 ${kvRank} 维，独立 RoPE 仅 ${ropeDim} 维）`,
        formulaTex: noPE
          ? "c_t^{KV}=h_tW^{DKV},\\; k_t^S=h_tW^{KS}"
          : "c_t^{KV}=h_tW^{DKV},\\; k_t^R=\\operatorname{RoPE}(h_tW^{KR})",
      },
      {
        id: "cache",
        opIds: ["kv"],
        label: "2. 共享 Latent 缓存",
        caption: `合并 Key 与 Value 缓存，每个 Token 仅保存 1 条 ${kvRank}+${keyWidth} 维 Latent`,
        formulaTex: `\\text{Cache}_{\\text{tok}} = ${kvRank} + ${keyWidth}`,
      },
      {
        id: "absorb",
        opIds: ["q", "q-nope"],
        label: isPrefill ? "3. 并行展开上投影" : "3. Decode 矩阵吸收",
        caption: isPrefill
          ? "Prefill 计算密集：批量上投影还原多头 K/V，充分利用矩阵计算吞吐"
          : "Decode 访存受限：将上投影吸收到 Q 侧，直读低秩 Latent 而不展开多头 K",
        formulaTex: isPrefill
          ? "K^C = C^{KV} W^{UK},\\; V^C = C^{KV} W^{UV}"
          : "\\tilde{q}_t^C = q_t^C (W^{UK})^\\top",
      },
      {
        id: "score",
        opIds: ["attn-score", "softmax", "sink"],
        label: noPE ? "4. 内容与共享 Key 联合打分" : "4. 内容与位置联合打分",
        caption: noPE
          ? "内容分数与共享 Key 分数相加，再做 Softmax 归一化。"
          : "内容 Latent 分数与解耦 RoPE 位置分数相加，经 Softmax 归一化",
        formulaTex: isPrefill
          ? `S=\\tfrac{Q^C(K^C)^\\top + S^{${noPE ? "S" : "R"}}}{\\sqrt{d_k}}+M`
          : noPE
            ? "s_t = \\tfrac{\\tilde{q}_t^C (C^{KV})^\\top + q_t^S (K^S)^\\top}{\\sqrt{d_k}}"
            : "s_t = \\tfrac{\\tilde{q}_t^C (C^{KV})^\\top + q_t^R (K^R)^\\top}{\\sqrt{d_k}}",
      },
      {
        id: "out",
        opIds: ["out", "reduce", "output-gate", "gate", "post-norm"],
        label: isPrefill ? "5. 加权聚合与输出" : "5. Latent 聚合与输出",
        caption: isPrefill
          ? "按各头权重汇总展开后的 Value，拼接并投影回残差流"
          : "先在低秩 Latent 空间完成加权聚合，最后乘上投影矩阵恢复 V 维度并投影回残差流",
        formulaTex: isPrefill
          ? "U = \\operatorname{Concat}_h(A_h V_h)W^O"
          : "u_t = \\operatorname{Concat}_h\\!\\left((a_{t,h} C^{KV}) W^{UV}_h\\right) W^O",
      },
    ],
    csa: [
      {
        id: "proj",
        opIds: ["latent", "q", "norm"],
        label: "1. 低秩 Q 与共享 KV",
        caption: `Q 走低秩双投影（${qHeads} 头），KV 经共享矩阵压缩为单条 ${kvRank} 维向量`,
        formulaTex: `q_t = \\operatorname{RoPE}(h_t W_{q,a} W_{q,b}),\\; c_t = h_t W_{kv}`,
      },
      {
        id: "compress",
        opIds: hca ? ["compress"] : ["compress", "cache"],
        label: hca ? `2. ${ratio} 倍分层压缩` : `2. ${ratio} 倍序列重叠压缩`,
        caption: `序列压缩器每 ${ratio} 个历史 Token 门控融合为 1 条压缩 KV，减少缓存条目数`,
        formulaTex: `\\bar{c}_m = \\sum_{i \\in \\Omega_m} \\alpha_{m,i} \\odot c_i\\; (\\text{步长 } ${ratio})`,
      },
      {
        id: "indexer",
        opIds: hca ? ["cache"] : ["topk", "index-score", "index-key"],
        label: hca ? "3. 读取全部压缩 KV" : "3. 稀疏索引选 Top-K",
        caption: hca
          ? "HCA 读取全部已完成的压缩 KV，不做索引筛选。"
          : `独立轻量 Indexer 扫描压缩缓存，选出最相关的 Top-${topK} 条压缩 KV`,
        formulaTex: hca
          ? `I_t=\\{1,\\ldots,\\lfloor (t+1)/${ratio}\\rfloor\\}`
          : `I_t = \\operatorname{TopK}_{${topK}}\\Big(\\sum_r w_r \\operatorname{ReLU}(q^I_r \\cdot k^I_m)\\Big)`,
      },
      {
        id: "window",
        opIds: ["kv", "visible"],
        label: "4. 拼接局部滑窗 KV",
        caption: `最近至多 ${window} 个 Token 与${hca ? "全部已完成的" : `至多 ${topK} 条`}压缩 KV 拼接`,
        formulaTex: `S_t = \\bar{C}[I_t] \\;\\Vert\\; C_{[t-${window}+1 : t]}`,
      },
      {
        id: "score",
        opIds: ["attn-score", "softmax", "sink"],
        label: "5. 联合打分与 Softmax",
        caption: hca
          ? "联合打分的条目数随已完成的压缩条目数量增加。"
          : `主注意力单步最多对 ${topK + window} 个条目打分。`,
        formulaTex: `|S_t| \\le ${hca ? `\\lfloor (t+1)/${ratio}\\rfloor` : topK} + ${window},\\; a_t = \\operatorname{softmax}(q_t S_t^\\top / \\sqrt{d},\\, b_{\\text{sink}})`,
      },
      {
        id: "out",
        opIds: ["wo-a", "out", "reduce", "inverse"],
        label: "6. Inverse RoPE 与分组低秩输出",
        caption: `对 RoPE 通道应用 Inverse RoPE，再经分组低秩投影写回残差流。相对全维度投影节省 ${woSavingPct}% 的参数。`,
        formulaTex: `u_t = \\operatorname{Concat}_g\\!\\left(R_t^{-1}(O_{t,g}) W^O_{a,g}\\right) W^O_b`,
      },
    ],
    csa2: [
      {
        id: "proj",
        sourceLayer: bound && ownerLayer !== l.index ? ownerLayer : undefined,
        opIds: ["compress", "cache"],
        label: "1. 源层写入共享 KV",
        caption: cedDecoder
          ? `CED 解码器的全局 KV 由 L${ownerLayer} 从编码器末层 L${ownerLayer - 1} 的输出投影得到，后续层共享。`
          : `源层 L${ownerLayer} 写入全局 KV，同组后续层复用这份缓存，各层的局部滑窗 KV 仍独立计算。`,
        formulaTex: cedDecoder
          ? `C_{\\text{shared}}=\\operatorname{KV}_{L${ownerLayer}}(H_{\\text{enc}})`
          : `C_{\\text{shared}} = C^{(L_{${ownerLayer}})}`,
      },
      {
        id: "pool",
        sourceLayer: bound && ownerLayer !== l.index ? ownerLayer : undefined,
        opIds:
          reindexLayer === null
            ? ["index-score", "index-q", "index-weights", "index-key", "wk"]
            : ["blocks", "candidates"],
        label: reindexLayer === null ? "2. 源层计算索引" : "2. 生成块级候选池",
        caption:
          reindexLayer === null
            ? `L${ownerLayer} 每 ${ratio} 个位置生成一个压缩条目，选出至多 ${topK} 条供同组共享。`
            : `源层全量索引后按块取最大值，生成至多 ${fmtComma(candidatePoolSize)} 条的候选池供下游筛选`,
        formulaTex:
          reindexLayer === null
            ? `I^{(L_{${ownerLayer}})}=\\operatorname{TopK}_{${topK}}(s^{(L_{${ownerLayer}})})`
            : `P = \\operatorname{BlockMax}(s^{(L_{${ownerLayer}})}),\\; |P| \\le ${candidatePoolSize}`,
      },
      {
        id: "reindex",
        sourceLayer: bound && reindexLayer !== null && reindexLayer !== l.index ? reindexLayer : undefined,
        opIds:
          reindexLayer === null
            ? ["topk"]
            : ["topk", "index-score", "index-q", "index-weights", "index-key", "wk"],
        label: reindexLayer === null ? "3. 直接复用索引" : "3. 候选池 Reindex 与索引复用",
        caption: [
          reindexLayer !== null ? `L${reindexLayer} 在候选池内重算 Top-${topK}。` : "",
          reuseLayer !== null
            ? `L${reuseLayer} 直接复用 L${indexLayer} 选中的位置。`
            : "本组没有额外的索引复用层。",
        ].join(""),
        formulaTex: [
          reindexLayer !== null
            ? `I^{(L_{${indexLayer}})} = \\operatorname{TopK}_{${topK}}(s^{(L_{${indexLayer}})}[P])`
            : "",
          reuseLayer !== null ? `I^{(L_{${reuseLayer}})} = I^{(L_{${indexLayer}})}` : `|I| \\le ${topK}`,
        ]
          .filter(Boolean)
          .join(",\\;"),
      },
      {
        id: "window",
        opIds: ["visible", "kv", "kvproj", "kvnorm", "kv-rope"],
        label: "4. 拼接本层独立滑窗",
        caption: `每层保留各自局部滑窗（W=${window}）与可学习 Sink，与共享全局 KV 联合归一化`,
        formulaTex: `S^{(l)}_t = C_{\\text{shared}}[I^{(l)}] \\;\\Vert\\; C^{(l)}_{\\text{SWA}(${window})}`,
      },
      {
        id: "score",
        opIds: ["attn-score", "softmax", "sink", "q", "qproj", "qnorm", "latent", "norm"],
        label: "5. 本层独立 Q 打分",
        caption: "即使多层共享同一份 KV 与 Top-K，每层独立主 Q 仍可算出不同的注意力分布",
        formulaTex:
          "a^{(l)}_t = \\operatorname{softmax}\\!\\left(\\tfrac{q^{(l)}_t (S^{(l)}_t)^\\top}{\\sqrt{d}},\\, b^{(l)}_{\\text{sink}}\\right)",
      },
      {
        id: "out",
        opIds: ["inverse", "wo-a", "out", "reduce"],
        label: "6. Inverse RoPE 与分组低秩输出",
        caption: "输出施加 Inverse RoPE 还原坐标系，经分组低秩输出矩阵投影写回残差流",
        formulaTex: "u^{(l)}_t = \\big(R_t^{-1}(a^{(l)}_t S^{(l)}_t)\\big) W^O_a W^O_b",
      },
    ],
    rope: [
      {
        id: "proj",
        opIds: ["Qproj", "Kproj", "v", "norm"],
        label: "1. 投影生成 Q / K / V",
        caption: "输入先经标准线性投影得到内容向量 Q、K、V；RoPE 仅作用于 Q 与 K，不旋转 V",
        formulaTex: "q_m = x_m W^Q,\\; k_n = x_n W^K,\\; v_n = x_n W^V",
      },
      {
        id: "rotate",
        opIds: ["q", "kv-rope", "kv"],
        label: "2. 按位置做多频旋转",
        caption: "将头维度两两配对为多个二维平面，按绝对位置 m、n 乘以不同角频率的旋转矩阵",
        formulaTex: "\\tilde{q}_m = R_{\\Theta,m}\\, q_m,\\; \\tilde{k}_n = R_{\\Theta,n}\\, k_n",
      },
      {
        id: "relative",
        opIds: ["attn-score"],
        label: "3. 点积只依赖相对位置",
        caption: "旋转矩阵满足正交性，Q 与 K 点积时绝对位置相消，分数严格只依赖相对距离 n - m",
        formulaTex: "\\langle R_m q_m, R_n k_n \\rangle = q_m^\\top R_{n-m} k_n",
      },
      {
        id: "variants",
        opIds: ["inverse"],
        label: "4. MLA 解耦与 V4 Inverse RoPE",
        caption: "MLA 将 RoPE 拆出独立 64 维以保持矩阵吸收；V4 共享 KV 需在输出前乘 Inverse RoPE 还原坐标系",
        formulaTex: "o_t = R_t^{-1}\\sum_i a_{t,i} \\tilde{v}_i",
      },
    ],
    swa: [
      {
        id: "proj",
        opIds: ["qproj", "q", "norm", "qnorm", "latent", "kvproj", "kvnorm", "kv-rope"],
        label: swaShared ? "1. Q 与共享 KV" : "1. 常规 Q / K / V 投影",
        caption: swaShared
          ? `${qHeads} 个 Q 头。图中 K、V 分路示意逻辑读取，实际每位置共享 ${archKvPerToken} 维缓存。`
          : `前端投影与 GQA 一致（${qHeads} Q / ${kvHeads} KV），优化完全发生在缓存组织与掩码范围`,
        formulaTex: swaShared
          ? `q_t=f_Q(h_t),\\; c_t=f_{KV}(h_t),\\; c_t\\in\\mathbb R^{${archKvPerToken}}`
          : `q_t = h_t W^Q,\\; k_t = h_t W^K,\\; v_t = h_t W^V`,
      },
      {
        id: "ring",
        opIds: ["kv", "cache", "context", "window"],
        label: "2. 定长 Ring Buffer 覆写",
        caption: `KV 缓存固定为 W=${window} 的 Ring Buffer，新 Token 覆盖最旧 Slot，显存上限固定`,
        formulaTex: `\\text{slot}(t) = t \\bmod ${window},\\; \\text{Mem} = O(W)`,
      },
      {
        id: "sink",
        opIds: ["sink", "attn-score", "softmax"],
        label: "3. 窗口打分与 Attention Sink",
        caption: "将可学习 Sink 标量拼入 Softmax 分母吸收多余注意力权重，避免滑出句首后分布异常",
        formulaTex: `a_{t,i} = \\frac{e^{s_{t,i}}}{e^{b_{\\text{sink}}} + \\sum_{j=t-W+1}^{t} e^{s_{t,j}}}`,
      },
      {
        id: "out",
        opIds: ["out", "reduce", "inverse", "wo-a", "gate", "output-gate", "post-norm"],
        label: "4. 仅聚合窗口 Value 与输出",
        caption: "Sink 不贡献任何 Value 向量，输出仅由局部窗口加权聚合后写回残差流",
        formulaTex: "u_t = \\operatorname{Concat}_h\\!\\left(\\sum_{i=t-W+1}^{t} a_{t,i} v_i\\right) W^O",
      },
    ],
    dsa: [
      {
        id: "proj",
        opIds: ["latent", "q", "q-nope", "norm"],
        label: bound && share.reuseTopK ? "1. 本层主干投影" : "1. 主干与索引双路投影",
        caption:
          bound && share.reuseTopK
            ? "本层独立生成 Q 和 KV Latent，索引来自上游层。"
            : `在 MLA 共享 Latent 缓存旁，单独投影出低维轻量索引向量（${indexHeads} 索引头）`,
        formulaTex:
          bound && share.reuseTopK
            ? "c_t^{KV}=h_tW^{DKV}"
            : `c_t^{KV}=h_tW^{DKV},\\; q_t^I=h_tW^{IQ},\\; k_t^I=h_tW^{IK}`,
      },
      {
        id: "index",
        opIds:
          bound && share.reuseTopK
            ? ["topk"]
            : ["index-score", "index-key", "index-norm", "index-weights", "pool"],
        label:
          share.reuseTopK && bound
            ? "2. 跨层复用索引"
            : plan.pool && bound
              ? "2. IndexPool 分组筛选"
              : "2. Lightning Indexer 全量打分筛选",
        caption:
          share.reuseTopK && bound
            ? `本层复用 L${l.selection} 选中的位置。图中索引打分为源层示意。`
            : plan.pool && bound
              ? `每 ${plan.pool.size} 个位置池化为一组，选取至多 ${plan.pool.groups - 1} 个历史组并保留当前组可见位置。索引打分为示意。`
              : `轻量索引头经 ReLU 激活与头加权求和，对全部历史位置打分并选出 Top-${topK}`,
        formulaTex:
          share.reuseTopK && bound
            ? `\\Omega_t^{(${l.index})}=\\Omega_t^{(${l.selection})}`
            : plan.pool && bound
              ? `\\Omega_t=\\bigcup_{g\\in \\operatorname{TopK}_{${plan.pool.groups - 1}}(s)} G_g \\cup T_t`
              : `I_{t,j} = \\sum_{r=1}^{${indexHeads}} w_r \\operatorname{ReLU}(q^I_{t,r} \\cdot k^I_j),\\; \\Omega_t = \\operatorname{TopK}_{${topK}}(I_t)`,
      },
      {
        id: "gather",
        opIds: bound && share.reuseTopK ? ["kv"] : ["topk", "expand", "kv"],
        label: "3. 按索引稀疏读取 Latent",
        caption: `主注意力按索引从共享 KV Latent 缓存中读取至多 ${topK} 个位置。`,
        formulaTex: `C_{\\text{sel}} = C^{KV}[\\Omega_t],\\; |\\Omega_t| \\le ${topK}`,
      },
      {
        id: "out",
        opIds: ["out", "attn-score", "softmax", "sink", "reduce", "gate", "output-gate", "post-norm"],
        label: loopWindow ? "4. 首轮稀疏注意力" : "4. 稀疏主注意力与输出",
        caption: "多个主 Q 头共享同一套 Top-K 索引，但各自独立计算 Softmax 权重与输出投影",
        formulaTex: "u_t = \\operatorname{Attn}\\!\\left(q_t, C^{KV}[\\Omega_t]\\right) W^O",
      },
      ...(loopWindow
        ? [
            {
              id: "loop",
              opIds: [
                "joint",
                "pass-input",
                "pass-window",
                "pass-q",
                "banks",
                "saved",
                "pass-score",
                "pass-values",
                "pass-out",
              ],
              label: "5. 第二轮联合 Softmax",
              caption: `第二轮用新 Q 对首轮稀疏 KV 和本轮最近 ${loopWindow} 个位置重新打分。共用一个归一化分母，位置重叠时两轮的 KV 仍分别参与。`,
              formulaTex: String.raw`A_2=\operatorname{softmax}\!\left([S_{2,1}(\Omega_t);S_{2,2}(W)]\right)`,
            },
          ]
        : []),
    ],
    blocks: [
      {
        id: "partition",
        opIds: ["kv", "Kproj", "Knorm", "v", ...(!qsa ? ["norm"] : [])],
        label: "1. KV 按固定块切分",
        caption: `将历史 KV 划分为每块 ${blockSize} Token 的连续块，为块级筛选建立索引`,
        formulaTex: `B_m = [m \\cdot ${blockSize},\\; (m+1)${blockSize} - 1]`,
      },
      {
        id: "coarse",
        opIds: ["index-score", "index-q", "index-key", ...(qsa ? ["norm"] : [])],
        label: "2. 块级打分与筛选",
        caption: `MSA 取块内最大值、QSA 用压缩块 Key 打分，选出最相关的 Top-${topBlocks} 历史块`,
        formulaTex: `B_{\\text{sel}} = \\operatorname{TopK}_{${topBlocks}}\\big(s_{\\text{block}}(q_t, B_m)\\big)`,
      },
      {
        id: "gather",
        opIds: ["visible", "topk"],
        label: "3. 读取命中块全部 Token",
        caption: bound
          ? `命中块与${qsa ? "未完成块" : "当前块"}的可见位置取并集，后者最多 ${window} 个位置。`
          : "将命中块与局部滑窗拼接。",
        formulaTex: `I_t = \\bigcup_{m \\in B_{\\text{sel}}} B_m \\;\\cup\\; \\text{Window}_t`,
      },
      {
        id: "out",
        opIds: ["out", "attn-score", "softmax", "reduce", "gate", "output-gate", "Qproj", "Qnorm", "q"],
        label: "4. 细粒度打分与输出",
        caption: "在筛选后的稀疏 Token 集合上完成精确 Softmax 聚合，经输出投影写回残差流",
        formulaTex:
          "u_t = \\operatorname{softmax}\\!\\left(\\tfrac{q_t K[I_t]^\\top}{\\sqrt{d_k}}\\right) V[I_t] W^O",
      },
    ],
    delta: [
      {
        id: "proj",
        opIds: ["conv", "proj", "norm"],
        label: "1. 短卷积与门控投影",
        caption: "输入投影后对 Q、K、V 做因果短卷积，另一路产生衰减门和写入步长",
        formulaTex: "q_t, k_t, v_t = \\operatorname{SiLU}(\\operatorname{Conv1d}(x_{\\le t} W_{qkv}))",
      },
      {
        id: "decay",
        opIds: ["state", "gates"],
        label: "2. 定长状态矩阵衰减",
        caption: "不再保存线性增长的历史 KV，而是维护固定维度的状态矩阵，每步按衰减门缩放旧状态",
        formulaTex: "\\hat{S}_t = \\alpha_t \\odot S_{t-1}\\;\\; (S_t \\in \\mathbb{R}^{d_k \\times d_v})",
      },
      {
        id: "delta",
        opIds: ["delta"],
        label: "3. Delta Rule 误差修正写入",
        caption: "先用当前 K 查询状态中的旧值并计算预测误差，再按写入步长更新当前状态",
        formulaTex: "S_t = \\hat{S}_t + \\beta_t\\, k_t (v_t - \\hat{S}_t^\\top k_t)^\\top",
      },
      {
        id: "out",
        opIds: ["out", "gate", "z"],
        label: "4. 状态查询、门控与输出",
        caption: "用当前 Q 直接从状态矩阵读取结果，经输出门控与线性投影写回残差流，显存恒定",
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
      subtitle: "按头分组优化 KV Cache：多个 Q 头共享同一组 KV 缓存",
      supportsPhase: true,
      badges: [
        { text: `${qHeads} Q / ${kvHeads} KV`, tone: "teal" },
        { text: `KV 显存 -${Math.round((1 - kvHeads / qHeads) * 100)}%`, tone: "blue" },
      ],
    },
    mla: {
      title: "多头潜在注意力 · MLA",
      subtitle: "低秩 Latent 压缩：将 K/V 合并压缩为单条低秩向量，Decode 时吸收上投影矩阵",
      supportsPhase: true,
      badges: [
        { text: `Latent ${kvRank}+${keyWidth}`, tone: "teal" },
        { text: isPrefill ? "Prefill · 并行展开" : "Decode · 矩阵吸收", tone: "orange" },
      ],
    },
    csa: {
      title: hca ? "分层压缩注意力 · HCA" : "压缩稀疏注意力 · CSA",
      subtitle: hca
        ? "分组压缩历史 KV，局部滑窗与全部压缩 KV 联合打分"
        : "重叠压缩历史 KV + 轻量 Indexer 选 Top-K + 局部滑窗",
      supportsPhase: true,
      badges: [
        { text: `${ratio} 倍压缩`, tone: "teal" },
        { text: `${hca ? "全部压缩 KV" : `Top-${topK}`} + 滑窗 ${window}`, tone: "orange" },
      ],
    },
    csa2: {
      title: "跨层压缩稀疏注意力 · CSA2",
      subtitle:
        reindexLayer === null
          ? "同组层复用全局 KV 与源层索引"
          : "源层生成候选池，下游分组 Reindex 或复用索引",
      supportsPhase: true,
      badges: [
        {
          text: [ownerLayer, reindexLayer, reuseLayer]
            .filter((v) => v !== null)
            .map((v) => `L${v}`)
            .join(" / "),
          tone: "teal",
        },
        {
          text: reindexLayer === null ? `${ratio} 倍压缩` : `候选池 ${fmtComma(candidatePoolSize)}`,
          tone: "orange",
        },
      ],
    },
    rope: {
      title: "旋转位置编码 · RoPE",
      subtitle: "通过二维平面正交旋转为 Q / K 注入位置，使点积仅依赖相对距离",
      supportsPhase: false,
      badges: [
        { text: `RoPE 维度 ${ropeDim}`, tone: "blue" },
        { text: "相对位置不变性", tone: "orange" },
      ],
    },
    swa: {
      title: "滑动窗口注意力 · SWA",
      subtitle: "定长滑动窗口：用 Ring Buffer 锁定显存上限，辅以 Attention Sink 稳定分布",
      supportsPhase: true,
      badges: [
        { text: `定长滑窗 W = ${window}`, tone: "teal" },
        { text: "Attention Sink", tone: "orange" },
      ],
    },
    dsa: {
      title: "动态稀疏注意力 · DSA",
      subtitle: loopWindow
        ? `保留首轮 DSA 位置，第二轮增加 ${loopWindow} 位置的局部 KV 窗口`
        : "稀疏索引选择位置，主 MLA 读取选中的 Latent",
      supportsPhase: true,
      badges: [
        {
          text:
            indexSource !== null
              ? `索引来自 L${indexSource} · Top-${topK}`
              : `${indexHeads} 索引头 · Top-${topK}`,
          tone: "orange",
        },
        { text: `MLA Latent ${kvRank}+${keyWidth}`, tone: "teal" },
      ],
    },
    blocks: {
      title: "块级稀疏注意力 · MSA / QSA",
      subtitle: "块级稀疏筛选：先按固定块筛选，仅对选中块执行注意力计算",
      supportsPhase: true,
      badges: [
        { text: `块大小 ${blockSize} · 选 ${topBlocks} 块`, tone: "orange" },
        { text: "MSA / QSA 块索引", tone: "blue" },
      ],
    },
    delta: {
      title: "门控线性注意力 · GDN / KDA",
      subtitle: "定长循环状态：用门控衰减与 Delta Rule 更新维护定长状态矩阵，显存保持 O(1)",
      supportsPhase: true,
      badges: [
        { text: `定长状态 ${headDim}×${vHeadDim}`, tone: "teal" },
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
    loopWindow,
    indexSource,
    indexPool: bound && !!plan.pool,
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
    hca,
    qsa,
    noPE,
    keyWidth,
    stateHeads,
    convKernel,
    swaShared,
    cedDecoder,
    ownsLongKV: !bound || !share.reuseKV,
    ownerLayer,
    reindexLayer,
    reuseLayer,
    candidatePoolSize,
    steps: stepsByArch[arch],
  }
}

// A module path highlights one part of the flow. Use step IDs, not positions in the rail.
export function moduleStage(spec: ArchSpec, path: number, op?: string, contextLen?: number) {
  if (op) {
    const match = spec.steps.findIndex((step) => step.opIds.includes(op))
    if (match >= 0) return match
  }
  const secondary = path === 1
  const firstSlot = spec.ratio > 1 && contextLen === spec.ratio
  const focus: Partial<Record<SpineArch, string>> = {
    csa: secondary ? (firstSlot ? "compress" : "indexer") : "window",
    csa2: secondary ? (firstSlot ? "proj" : "reindex") : "window",
    dsa: spec.loopWindow ? (secondary ? "loop" : "index") : secondary ? "index" : "proj",
    blocks: secondary ? "gather" : "coarse",
    swa: "ring",
    gqa: "cache",
    mla: secondary ? "score" : "cache",
    delta: secondary ? "decay" : "proj",
  }
  const index = spec.steps.findIndex((step) => step.id === focus[spec.arch])
  return index >= 0 ? index : null
}

export function modulePath(m: Model, l: Layer, id: string) {
  if (inLoop(m, l)) return Number(id === "loop")
  switch (l.attention) {
    case "HCA":
    case "CSA":
      return Number(id === "compress" || id === "indexer")
    case "CSA2":
      return Number(id === "proj" || id === "pool" || id === "reindex")
    case "DSA":
      return Number(id === "index" || id === "gather")
    case "MSA":
    case "QSA":
      return Number(id === "gather")
    case "GDN":
    case "KDA":
      return Number(id === "decay" || id === "delta")
    case "MLA":
      return Number(id === "score")
    default:
      return 0
  }
}
