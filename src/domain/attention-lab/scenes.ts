import { attentionPlan } from "../mechanisms/attention.ts"
import { sharing } from "../mechanisms/flash.ts"
import { inLoop, type Attention, type Layer, type Model } from "../model.ts"

export type SceneId =
  "dense" | "rope" | "heads" | "mla" | "delta" | "dsa" | "blocks" | "compression" | "swa" | "csa2"

export type SceneGroup = "foundation" | "explicit_kv" | "recurrent_state"

export type SceneMeta = {
  id: SceneId
  group: SceneGroup
  title: string
  shortTitle: string
  subtitle: string
  badge: string
  summary: string
  attentions: Attention[]
}

export const SCENES: SceneMeta[] = [
  {
    id: "dense",
    group: "foundation",
    title: "标准缩放点积注意力",
    shortTitle: "SDPA 基础",
    subtitle: "QKV 投影、因果掩码、缩放 Softmax 与 Online Softmax 分块融合",
    badge: "基础",
    summary: "从最小张量逐步演示注意力计算流程，并验证 FlashAttention 分块 Online Softmax 的数值等价性。",
    attentions: [],
  },
  {
    id: "rope",
    group: "foundation",
    title: "RoPE 旋转位置编码",
    shortTitle: "RoPE 几何",
    subtitle: "二维复平面旋转、相对位置不变性与多频远程衰减",
    badge: "位置编码",
    summary: "可视化 Q 与 K 向量在不同频率平面上的旋转角度，验证点积仅依赖相对位置 m - n。",
    attentions: [],
  },
  {
    id: "heads",
    group: "foundation",
    title: "分组查询注意力 (MHA / GQA / MQA)",
    shortTitle: "MHA / GQA",
    subtitle: "Q 头与 KV 头分组共享、QK 归一化与输出门控",
    badge: "GQA",
    summary: "动态切换 KV 分组数，对比 MHA、GQA 与 MQA 的显存占用与各 Q 头的关注分布。",
    attentions: ["GQA"],
  },
  {
    id: "swa",
    group: "explicit_kv",
    title: "滑动窗口注意力与 Ring Buffer",
    shortTitle: "SWA / 滑窗",
    subtitle: "定长因果窗口、Ring Buffer 覆写与 Attention Sink",
    badge: "SWA",
    summary: "将显存与读取开销锁定在固定窗口 W 内，借助可学习 Sink 偏置稳定局部 Softmax 分布。",
    attentions: ["SWA"],
  },
  {
    id: "mla",
    group: "explicit_kv",
    title: "多头潜在注意力 (MLA)",
    shortTitle: "MLA Latent",
    subtitle: "低秩 KV 压缩缓存、矩阵吸收等价性与解耦 RoPE 分支",
    badge: "MLA",
    summary: "仅缓存低秩 Latent c_t，推导 Decode 阶段矩阵吸收的严格等价性及解耦 RoPE 的原因。",
    attentions: ["MLA"],
  },
  {
    id: "dsa",
    group: "explicit_kv",
    title: "动态稀疏注意力 (DSA)",
    shortTitle: "DSA 索引",
    subtitle: "轻量 ReLU Indexer、Top-K 读取、跨层索引复用与双轮循环",
    badge: "DSA",
    summary:
      "用轻量索引头筛选历史 Top-K 位置，在 MLA Latent 上执行稀疏主注意力，支持 IndexPool 与双轮联合打分。",
    attentions: ["DSA"],
  },
  {
    id: "blocks",
    group: "explicit_kv",
    title: "块级稀疏注意力 (MSA / QSA)",
    shortTitle: "MSA / QSA",
    subtitle: "块内最大值打分、压缩索引 Key 与末尾未满块保留",
    badge: "块稀疏",
    summary:
      "以固定块为粒度做块级筛选：MSA 对块内 Token 取最大值，QSA 将完整块压缩为单个索引 Key 并直接保留末尾未满块。",
    attentions: ["MSA", "QSA"],
  },
  {
    id: "compression",
    group: "explicit_kv",
    title: "压缩注意力 (CSA / HCA)",
    shortTitle: "CSA / HCA",
    subtitle: "步长压缩、逐通道门控池化、联合 Softmax 与 Inverse RoPE",
    badge: "CSA / HCA",
    summary:
      "将历史 Token 压缩为低秩压缩条目，配合局部滑窗与 Attention Sink 联合归一化，并在输出前执行 Inverse RoPE。",
    attentions: ["CSA", "HCA"],
  },
  {
    id: "csa2",
    group: "explicit_kv",
    title: "CSA2 跨层共享与候选池 Reindex",
    shortTitle: "CSA2 候选池",
    subtitle: "源层全局 KV 生成、块级候选池、Reindex 层二次 Top-K 与复用层独立主 Q",
    badge: "CSA2",
    summary:
      "跨层解耦 KV 生成、索引筛选与主注意力读取：源层生成块级候选池，Reindex 层仅在候选池内重算 Top-K。",
    attentions: ["CSA2"],
  },
  {
    id: "delta",
    group: "recurrent_state",
    title: "线性注意力与门控 Delta 规则 (GDN / KDA)",
    shortTitle: "GDN / KDA",
    subtitle: "矩阵结合律、标量与逐通道门控衰减、Delta Rule 状态更新",
    badge: "线性状态",
    summary: "利用矩阵乘法结合律将 KV 历史压缩为定长循环状态 S_t，对比标量衰减 (GDN) 与逐通道衰减 (KDA)。",
    attentions: ["GDN", "KDA"],
  },
]

export const SCENE_MAP: Record<SceneId, SceneMeta> = Object.fromEntries(
  SCENES.map((s) => [s.id, s]),
) as Record<SceneId, SceneMeta>

export function sceneForLayer(l: Layer): SceneId {
  switch (l.attention) {
    case "GQA":
      return "heads"
    case "MLA":
      return "mla"
    case "DSA":
      return "dsa"
    case "GDN":
    case "KDA":
      return "delta"
    case "MSA":
    case "QSA":
      return "blocks"
    case "CSA":
    case "HCA":
      return "compression"
    case "SWA":
      return "swa"
    case "CSA2":
      return "csa2"
  }
}

export function defaultModelForScene(models: Model[], scene: SceneId): { m: Model; l: Layer } {
  const findPair = (pred: (m: Model, l: Layer) => boolean): { m: Model; l: Layer } | null => {
    for (const m of models) {
      for (const l of m.layers) {
        if (pred(m, l)) return { m, l }
      }
    }
    return null
  }

  let match: { m: Model; l: Layer } | null = null
  switch (scene) {
    case "dense":
      match = findPair((m, l) => l.attention === "GQA" && !m.linear)
      break
    case "rope":
      match = findPair((m, l) => l.attention === "GQA" && m.rope > 0) ?? findPair((m) => m.rope > 0)
      break
    case "heads":
      match =
        findPair((m, l) => l.attention === "GQA" && m.heads > m.kvHeads && m.kvHeads > 1) ??
        findPair((_, l) => l.attention === "GQA")
      break
    case "mla":
      match =
        findPair((m, l) => l.attention === "MLA" && m.rope > 0) ?? findPair((_, l) => l.attention === "MLA")
      break
    case "delta":
      match = findPair((_, l) => l.attention === "GDN") ?? findPair((_, l) => l.attention === "KDA")
      break
    case "dsa":
      match =
        findPair(
          (m, l) => l.attention === "DSA" && (l.selection === null || l.selection === l.index) && !m.hy4,
        ) ?? findPair((_, l) => l.attention === "DSA")
      break
    case "blocks":
      match = findPair((_, l) => l.attention === "MSA") ?? findPair((_, l) => l.attention === "QSA")
      break
    case "compression":
      match = findPair((_, l) => l.attention === "CSA") ?? findPair((_, l) => l.attention === "HCA")
      break
    case "swa":
      match = findPair((_, l) => l.attention === "SWA")
      break
    case "csa2":
      match =
        findPair(
          (m, l) =>
            l.attention === "CSA2" && l.candidates !== null && l.selection === l.index && !!m.candidate,
        ) ?? findPair((_, l) => l.attention === "CSA2")
      break
  }

  if (match) return match
  const fallback = models[0]
  return { m: fallback, l: fallback.layers[0] }
}

export type LabStep = {
  id: string
  title: string
  subtitle: string
  formula: string
  summary: string
  plainHint: string
  supportsPhase: boolean
  opIds: string[]
}

export type LabOverlays = {
  noPE: boolean
  qkNorm: "head" | "layer" | "none"
  outputGate: boolean
  sink: boolean
  inverseRope: boolean
  indexPool: boolean
  inLoop: boolean
  channelDecay: boolean
  reuseIndex: number | null
  reuseKV: number | null
  candidatePool: number | null
  groupedWo: boolean
  gatedMLA: boolean
  mode: "csa" | "hca" | "msa" | "qsa" | null
}

export type LabLesson = {
  scene: SceneId
  meta: SceneMeta
  m: Model
  l: Layer
  steps: LabStep[]
  overlays: LabOverlays
  title: string
  subtitle: string
}

function buildOverlays(m: Model, l: Layer): LabOverlays {
  const plan = attentionPlan(m, l)
  const share = sharing(m, l)
  const groupedWo = !!(m.spec.outputGroups && m.spec.outputRank)
  const mode: LabOverlays["mode"] =
    l.attention === "CSA"
      ? "csa"
      : l.attention === "HCA"
        ? "hca"
        : l.attention === "MSA"
          ? "msa"
          : l.attention === "QSA"
            ? "qsa"
            : null
  return {
    noPE: plan.noPE,
    qkNorm: plan.grouped ? (m.qkNorm ?? "head") : "none",
    outputGate: plan.outputGate || !!m.gated || plan.noPE,
    sink: groupedWo || plan.gatedMLA,
    inverseRope: groupedWo,
    indexPool: !!plan.pool,
    inLoop: inLoop(m, l),
    channelDecay: l.attention === "KDA",
    reuseIndex: share.reuseTopK ? share.index : null,
    reuseKV: share.reuseKV ? share.kv : null,
    candidatePool: share.reselect ? share.candidate : share.publishes ? l.index : null,
    groupedWo,
    gatedMLA: plan.gatedMLA,
    mode,
  }
}

function stepsForScene(scene: SceneId, overlays: LabOverlays): LabStep[] {
  switch (scene) {
    case "dense":
      return [
        {
          id: "intuition",
          title: "直觉：词如何互相关注",
          subtitle: "先用一句真实短句理解 Q、K、V 的含义",
          formula:
            "\\operatorname{Attention}(Q,K,V)=\\operatorname{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V",
          summary:
            "读到一句话里的每个词时，模型用 Query 去匹配前面所有词的 Key，按权重把它们的 Value 融合成新的理解。",
          plainHint:
            "点选下面句子里的任意一个词，看看模型读到它时最关注前面哪几个词——连线越粗，注意力权重越高。",
          supportsPhase: true,
          opIds: ["attn-score", "softmax"],
        },
        {
          id: "qkv",
          title: "生成 Q / K / V",
          subtitle: "将输入隐状态映射为 Q、K、V 向量",
          formula: "Q = X W_Q,\\quad K = X W_K,\\quad V = X W_V",
          summary:
            "Prefill 阶段对全序列并行投影；Decode 阶段仅对当前新 Token 投影 Q，历史 K/V 直接从 KV Cache 读取。",
          plainHint:
            "把每个 Token 的向量分别线性投影为三份：用于查询的 Q、用于匹配的 K，以及用于加权汇总的内容 V。",
          supportsPhase: true,
          opIds: ["norm", "Qproj", "Kproj", "Vproj", "q", "kv", "v"],
        },
        {
          id: "score",
          title: "点积打分与缩放",
          subtitle: "度量 Q 与各历史 K 的相似度并按维度平方根缩放",
          formula: "S_{ij} = \\frac{q_i \\cdot k_j}{\\sqrt{d_h}}",
          summary: "将点积除以头维度的平方根，避免分数随维度增大而过度分散，使 Softmax 不易饱和。",
          plainHint:
            "用当前 Token 的 Q 与前面各 Token 的 K 做点积并除以维度平方根，防止数值过大导致 Softmax 梯度饱和。",
          supportsPhase: true,
          opIds: ["Qnorm", "Knorm", "attn-score"],
        },
        {
          id: "softmax",
          title: "掩码与 Softmax",
          subtitle: "屏蔽未来位置并将分数归一化为概率分布",
          formula: "A_{ij} = \\frac{\\exp(S_{ij} + M_{ij})}{\\sum_{u \\le i} \\exp(S_{iu})}",
          summary:
            "因果掩码将未来位置的分数设为负无穷，使其注意力权重为零。切换缩放可以比较权重分布的集中程度。",
          plainHint: "先屏蔽右侧未来位置防止信息泄露，再将可见位置的打分归一化为总和为 100% 的权重。",
          supportsPhase: true,
          opIds: ["softmax"],
        },
        {
          id: "weighted",
          title: "加权融合与输出",
          subtitle: "按注意力权重聚合 V 向量并拼接所有头投影回隐藏维度",
          formula: "O = A V,\\quad Y = \\operatorname{Concat}(O_1,\\ldots,O_H) W_O",
          summary: "每个位置的输出是可见 V 向量的加权和。将各头的结果拼接后，通过输出投影送回主干。",
          plainHint: "按注意力权重对前面各 Token 的 V 加权求和，再拼接各头结果经输出投影写回残差流。",
          supportsPhase: true,
          opIds: ["reduce", "output-gate", "gate", "out"],
        },
        {
          id: "online",
          title: "分块融合 (Flash)",
          subtitle: "FlashAttention 逐块维护运行最大值与重缩放因子",
          formula:
            "m_{\\mathrm{new}}=\\max(m,m_b),\\quad \\ell_{\\mathrm{new}}=e^{m-m_{\\mathrm{new}}}\\ell+\\ell_b",
          summary:
            "逐块更新最大值与累加器，无需在显存中保存完整的 N × N 注意力矩阵。结果在数学上与全量 Softmax 等价。",
          plainHint:
            "句子很长时没必要一次把整张大表存进显存，可以一小块一小块地边读边修正，最后算出的结果一模一样。",
          supportsPhase: false,
          opIds: [],
        },
      ]

    case "rope":
      return [
        {
          id: "circle",
          title: "复平面旋转几何",
          subtitle: "将特征成对视为二维向量按位置角旋转",
          formula:
            "R(\\theta)\\begin{bmatrix}x_0\\\\x_1\\end{bmatrix}=\\begin{bmatrix}x_0\\cos\\theta - x_1\\sin\\theta\\\\x_0\\sin\\theta + x_1\\cos\\theta\\end{bmatrix}",
          summary: "Q 和 K 分别按各自的位置旋转。旋转角随位置变化，向量长度保持不变。",
          plainHint: "按 Token 的绝对位置施加二维平面旋转，位置越靠后旋转角越大，但向量模长保持不变。",
          supportsPhase: false,
          opIds: ["q", "kv", "kv-rope"],
        },
        {
          id: "relative",
          title: "相对位置不变性",
          subtitle: "正交旋转的内积只依赖相对位置 m - n",
          formula: "(R_{m\\theta}q)^\\top (R_{n\\theta}k) = q^\\top R_{(n-m)\\theta} k",
          summary: "将 Query 位置与 Key 位置同步平移 +1，绝对旋转角均改变，但夹角与点积严格保持恒等。",
          plainHint: "将两个位置同时平移相同步数，夹角与点积结果保持严格不变，注意力只取决于相对距离。",
          supportsPhase: false,
          opIds: ["attn-score"],
        },
        {
          id: "freqs",
          title: "多频旋转与远程衰减",
          subtitle: "高频捕捉局部语法，低频承载长距离语义关联",
          formula: "\\theta_k = \\mathrm{base}^{-2k/d},\\quad \\Delta\\phi_k = (m-n)\\theta_k",
          summary: "切换不同频段观察旋转速率变化；多频分量叠加后随相对距离自然呈现远程衰减特性。",
          plainHint: "高频分量旋转快，适合捕捉局部相邻关系；低频分量旋转慢，适合关联较远位置的语义。",
          supportsPhase: false,
          opIds: ["q-nope"],
        },
      ]

    case "heads":
      return [
        {
          id: "grouping",
          title: "MHA / GQA / MQA 头分组",
          subtitle: "多个 Q 头共享同一组 KV 头以成倍压缩 KV Cache",
          formula: "K_h = K_{\\lfloor h / G \\rfloor},\\quad V_h = V_{\\lfloor h / G \\rfloor}",
          summary: "同一组的 Q 头共享 K 和 V，各自使用独立的 Q 投影。调整 KV 组数可以观察共享范围的变化。",
          plainHint: "多个 Q 头共用同一份 K/V 缓存，在保留各自关注重点的同时成倍降低 KV Cache 显存。",
          supportsPhase: true,
          opIds: ["norm", "Qproj", "Kproj", "Vproj", "q", "kv", "v"],
        },
        {
          id: "qk",
          title: "QK 归一化与分组打分",
          subtitle: "逐头或跨头 RMSNorm 稳定注意力 Logits 尺度",
          formula:
            "S^{(h)}_{ij} = \\frac{\\operatorname{Norm}(q^{(h)}_i)\\cdot\\operatorname{Norm}(k^{(g)}_j)}{\\sqrt{d_h}}",
          summary: "即使共享相同的 K/V 缓存，不同 Q 头仍通过各自的 Q 权重关注完全不同的历史位置。",
          plainHint: "先对 Q 和 K 执行 RMSNorm 稳定数值尺度，即使共用同一份 K/V，各 Q 头仍可关注不同位置。",
          supportsPhase: true,
          opIds: ["Qnorm", "Knorm", "attn-score", "softmax"],
        },
        {
          id: "out",
          title: "多头拼接、输出门控与投影",
          subtitle: "汇总各 Q 头输出并可选施加逐通道 Sigmoid 门控",
          formula: overlays.outputGate
            ? "y_i = W_O\\big(\\sigma(W_g h_i) \\odot \\operatorname{Concat}_h(O^{(h)}_i)\\big)"
            : "y_i = W_O\\operatorname{Concat}_h(O^{(h)}_i)",
          summary: "多头输出沿特征维拼接；在门控架构中，独立门控分支按通道加权注意力输出后再投影回残差流。",
          plainHint: "将各头输出拼接，可选经过 Sigmoid 门控按通道加权过滤后，通过输出投影写回残差流。",
          supportsPhase: true,
          opIds: ["reduce", "output-gate", "gate", "out"],
        },
      ]

    case "mla":
      return [
        {
          id: "compress",
          title: "低秩 KV Latent 压缩",
          subtitle: "只缓存低秩 Latent c_t 而非逐头展开的 K / V",
          formula: "c_t = \\operatorname{Norm}(W_{DKV} h_t) \\in \\mathbb{R}^{d_c}",
          summary: "下投影将历史信息压缩到低维 Latent 空间，减少每个 Token 的 KV Cache 占用。",
          plainHint:
            "不再分别缓存所有头展开后的 K 和 V，而是将其压成一条低秩 Latent 向量存入缓存，大幅节省显存。",
          supportsPhase: true,
          opIds: ["norm", "latent", "kv"],
        },
        {
          id: "absorb",
          title: "矩阵吸收等价性",
          subtitle: "Decode 阶段将上投影矩阵吸收到 Q 侧避免显式展开 K",
          formula: "q_C (c U_K)^\\top = (q_C U_K^\\top) c^\\top",
          summary:
            "对比展开路径与吸收路径：两者输出在数值精度内严格相等，但吸收路径无需在显存中显式展开高维 K。",
          plainHint:
            "Decode 时无需把低秩缓存重新展开为高维 K，直接把上投影矩阵合并进 Q 即可，数值结果完全等价。",
          supportsPhase: true,
          opIds: ["q", "q-nope", "attn-score", "softmax"],
        },
        {
          id: "decoupled",
          title: overlays.noPE ? "共享 NoPE 分支" : "解耦 RoPE 位置分支",
          subtitle: overlays.noPE
            ? "以共享 NoPE Key 补充信息，保持矩阵吸收等价性"
            : "为何不能把 RoPE 直接耦合到内容 Key 上",
          formula: overlays.noPE
            ? "S_{ij} = \\frac{q_{C,i} U_K^\\top c_j^\\top + q_{S,i} k_{S,j}^\\top}{\\sqrt{d}}"
            : "S_{ij} = \\frac{q_{C,i} U_K^\\top c_j^\\top + \\operatorname{RoPE}(q_{R,i})\\cdot\\operatorname{RoPE}(k_{R,j})}{\\sqrt{d_C + d_R}}",
          summary:
            "在耦合 RoPE 的反例中，旋转取决于历史位置，无法把整个 K 上投影提前吸收到 Q 投影中。解耦后，内容分支可以单独吸收。",
          plainHint: overlays.noPE
            ? "用一条独立的 NoPE 共享分支补充信息，既不破坏 Latent 的矩阵吸收等价性，又能维持长上下文表达。"
            : "若将 RoPE 直接施加在内容 Key 上会阻碍矩阵吸收，因此需要把位置分量拆成独立分支分别打分后相加。",
          supportsPhase: false,
          opIds: ["kv-rope", "q-nope"],
        },
        {
          id: "output",
          title: "Latent 聚合与 V 上投影",
          subtitle: "先按注意力权重聚合低秩 Latent，再映射回 V 维度与隐藏维度",
          formula: "O = (A C) U_V = A (C U_V)",
          summary:
            "V 侧的上投影可以放在加权求和后执行，或与输出投影合并。Decode 时无需缓存各头展开后的 V 向量。",
          plainHint:
            "同样先在低秩 Latent 空间完成加权聚合，最后再乘上投影矩阵恢复输出维度，避免缓存完整的 V。",
          supportsPhase: true,
          opIds: ["reduce", "output-gate", "gate", "out"],
        },
      ]

    case "delta":
      return [
        {
          id: "assoc",
          title: "线性注意力与结合律",
          subtitle: "去掉 Softmax 后可将 (Q K^T) V 重排为 Q (K^T V)",
          formula:
            "(q_t K_{\\le t}^\\top) V_{\\le t} = q_t \\left(\\sum_{j \\le t} k_j v_j^\\top\\right) = q_t S_t",
          summary:
            "左侧逐个与历史 K 计算点积。右侧先把历史 K 和 V 累积成固定大小的状态矩阵，再用 Q 向量读取。",
          plainHint:
            "去掉 Softmax 后利用结合律调整乘法顺序，就能把不断增长的历史 KV 压缩为固定大小的状态矩阵。",
          supportsPhase: false,
          opIds: ["proj", "conv"],
        },
        {
          id: "decay",
          title: "门控衰减 (GDN vs KDA)",
          subtitle: "对比标量统一衰减与逐 Key 维度独立衰减",
          formula: overlays.channelDecay
            ? "\\bar{S}_t = \\operatorname{diag}(\\alpha_t) S_{t-1},\\quad \\alpha_t \\in (0,1)^{d_k}"
            : "\\bar{S}_t = \\alpha_t S_{t-1},\\quad \\alpha_t \\in (0,1)",
          summary: "GDN 在同一头内对整张状态矩阵使用相同的衰减系数。KDA 为每个 Key 维度分别学习衰减系数。",
          plainHint: overlays.channelDecay
            ? "写入新信息前先按通道衰减旧状态：KDA 为每个 Key 维度学习独立衰减系数，可选择性保留历史特征。"
            : "写入新信息前先用标量衰减率整体缩放旧状态，为新输入腾出状态容量，可切换步数观察衰减过程。",
          supportsPhase: false,
          opIds: ["gates", "state"],
        },
        {
          id: "delta",
          title: "Delta Rule 误差修正",
          subtitle: "先从旧状态查询预测值，再仅写入残差误差",
          formula: "S_t = \\bar{S}_t + \\beta_t k_t (v_t - \\bar{S}_t^\\top k_t)^\\top",
          summary:
            "先用当前 K 从衰减后的状态查询预测值，再按步长写入目标值与预测值的差，减少对已有记忆的重复写入。",
          plainHint:
            "写入新状态前先查询当前 K 对应的旧值，只把目标与预测的差值写回，避免重复写入干扰旧状态。",
          supportsPhase: false,
          opIds: ["delta"],
        },
        {
          id: "readout",
          title: "状态查询与输出门控",
          subtitle: "以当前 Q 读取循环状态并经归一化与门控输出",
          formula:
            "o_t = S_t^\\top q_t,\\quad y_t = W_O\\big(\\operatorname{Gate}(\\operatorname{Norm}(o_t))\\big)",
          summary: "每步 Decode 仅读写 O(1) 固定大小状态矩阵，显存与单步延迟不随上下文长度线性增长。",
          plainHint: "每步生成只需读写这张固定大小的状态矩阵，无论上下文多长，显存占用和单步开销都保持恒定。",
          supportsPhase: false,
          opIds: ["gate", "z", "out"],
        },
      ]

    case "dsa": {
      const steps: LabStep[] = [
        {
          id: "indexer",
          title: overlays.indexPool ? "IndexPool 池化与索引打分" : "轻量 ReLU Indexer 打分",
          subtitle: "对各索引头的点积应用 ReLU，再按头加权求和",
          formula: "I_j = \\sum_{h=1}^{H_I} w_h \\operatorname{ReLU}(q_h^I \\cdot k_j^I)",
          summary: "Indexer 先为候选位置打分并筛选，主注意力再对入选位置独立计算注意力权重。",
          plainHint: "长上下文全量打分开销高，先用轻量的低维 Indexer 对历史 Token 打分筛选出候选位置。",
          supportsPhase: true,
          opIds: ["index-key", "index-norm", "index-weights", "index-score", "pool"],
        },
        {
          id: "topk",
          title: "Top-K 读取与跨层复用",
          subtitle: "仅读取分数最高的 K 个历史 Latent 位置",
          formula: "\\mathcal{I} = \\operatorname{TopK}(I, K),\\quad C_{\\mathcal{I}} = C[\\mathcal{I}]",
          summary:
            overlays.reuseIndex !== null
              ? `本层跳过重复索引打分，直接复用 L${overlays.reuseIndex} 选出的 Top-K 索引集合，再结合本层独立 KV Latent 计算。`
              : "所有主注意力头共享同一组稀疏索引位置，只需从 MLA Latent 缓存中读取至多 K 条。",
          plainHint:
            overlays.reuseIndex !== null
              ? "本层直接复用上游层选出的 Top-K 索引，省去索引打分开销，再读取本层自己的 KV Latent 缓存。"
              : "仅保留得分最高的 K 个历史位置，其余位置跳过不参与主注意力计算，显著降低访存与计算量。",
          supportsPhase: true,
          opIds: ["topk", "expand", "saved"],
        },
        {
          id: "main",
          title: "稀疏主注意力与多头关注差异",
          subtitle: "共享同一稀疏集合，各主 Q 头独立计算注意力权重",
          formula: overlays.gatedMLA
            ? "y = W_O\\big(\\sigma(W_g h) \\odot \\operatorname{MLA}_{\\mathcal{I}, b}(Q, C_{\\mathcal{I}})\\big)"
            : "O^{(h)} = \\operatorname{softmax}\\!\\left(\\frac{q^{(h)} K_{\\mathcal{I}}^\\top}{\\sqrt{d}}\\right) V_{\\mathcal{I}}",
          summary:
            "索引集合跨头共享，但每个主头拥有独立的 Q 投影，因而在同一组稀疏位置上产生不同的权重分布。",
          plainHint: "虽然所有头共享相同的 Top-K 位置集合，但各自使用独立的 Q 投影，因此关注重点仍不相同。",
          supportsPhase: true,
          opIds: ["q", "q-nope", "kv", "attn-score", "softmax", "sink", "reduce", "output-gate", "out"],
        },
      ]
      if (overlays.inLoop) {
        steps.push({
          id: "loop",
          title: "两轮循环联合打分",
          subtitle: "第二轮复用首轮 Top-K 稀疏 KV 并与本轮局部滑窗联合归一化",
          formula:
            "y_2 = \\operatorname{Attn}\\big(Q_2, [K_1[\\mathcal{I}]; K_{2,W}], [V_1[\\mathcal{I}]; V_{2,W}]\\big)",
          summary:
            "循环块第二轮不重算 Indexer，而是用新 Q 同时对首轮稀疏位置和本轮局部滑窗做单次联合 Softmax。",
          plainHint: "第二轮跳过索引打分，直接将首轮选中的稀疏 KV 与本轮局部滑窗拼接后做一次联合 Softmax。",
          supportsPhase: false,
          opIds: [
            "pass-input",
            "pass-window",
            "pass-q",
            "banks",
            "pass-score",
            "joint",
            "pass-values",
            "pass-out",
          ],
        })
      }
      return steps
    }

    case "blocks":
      return [
        {
          id: "block-score",
          title:
            overlays.mode === "qsa" ? "块压缩索引 Key 与块打分 (QSA)" : "逐 Token 打分与块内最大值 (MSA)",
          subtitle:
            overlays.mode === "qsa"
              ? "将每个完整历史块压缩为单个索引 Key 再打分"
              : "每个块取块内最大相关性分数作为块级评分",
          formula:
            overlays.mode === "qsa"
              ? "k_b^I = \\operatorname{Compress}(k_{t \\in b}^I),\\quad s_b = \\operatorname{ReLU}(q^I \\cdot k_b^I)"
              : "s_b = \\max_{t \\in b} \\operatorname{ReLU}(q^I \\cdot k_t^I)",
          summary:
            "通过切换 MSA 与 QSA 模式对比两种块级索引策略：MSA 取块内最大值，QSA 先压缩块 Key 减少索引比对次数。",
          plainHint:
            overlays.mode === "qsa"
              ? "把完整块压缩为单条索引 Key，一次点积即可为整个块打分，降低索引阶段计算量。"
              : "按固定大小分块，先对块内 Token 逐一打分，再取每块最大值代表该块的相关程度。",
          supportsPhase: true,
          opIds: ["index-q", "index-key", "index-score"],
        },
        {
          id: "block-select",
          title: "Top-B 块选择与局部保留",
          subtitle: "选中最高分历史块并保留当前局部/末尾未满块",
          formula: "\\mathcal{I} = \\bigcup_{b \\in \\operatorname{TopB}(s)} b \\cup T_{\\mathrm{local}}",
          summary:
            "Top-K 块数控制读取的连续内存块数量，同时将当前局部块或末尾未满块直接并入可见集合，保留局部上下文。",
          plainHint: "选取分数最高的若干历史块，同时保留当前局部块或末尾未满块，确保近期上下文不丢失。",
          supportsPhase: true,
          opIds: ["topk", "visible"],
        },
        {
          id: "block-attn",
          title: "块稀疏因果注意力与门控输出",
          subtitle: "在展开后的稀疏位置集合上执行分组因果注意力",
          formula: overlays.outputGate
            ? "y = W_O\\big(\\sigma(g) \\odot \\operatorname{Attn}_{\\mathcal{I}}(Q, K, V)\\big)"
            : "y = W_O\\operatorname{Attn}_{\\mathcal{I}}(Q, K, V)",
          summary: "主注意力在选中的连续块上保持连续访存局部性，各 Q 头共享 KV 分组并独立聚合结果。",
          plainHint: "对选中的连续块执行注意力计算，块内连续布局对硬件访存更友好。",
          supportsPhase: true,
          opIds: ["q", "kv", "v", "attn-score", "softmax", "reduce", "output-gate", "out"],
        },
      ]

    case "compression":
      return [
        {
          id: "compress",
          title: overlays.mode === "hca" ? "大步长非重叠分层压缩 (HCA)" : "重叠分组与门控 Softmax 池化 (CSA)",
          subtitle: "用逐通道门控权重替代均匀平均池化，保留关键 Token 特征",
          formula: "z_c = \\sum_{t \\in G} \\operatorname{softmax}_t(g_{t,c}) \\cdot x_{t,c}",
          summary:
            "对比门控池化与均值池化：每个特征通道独立分配 Softmax 权重，避免重要信息被组内噪声 Token 稀释。",
          plainHint: "将较早的历史 Token 分组，由门控为各通道分配权重，把一组历史内容压缩为单条压缩 KV。",
          supportsPhase: true,
          opIds: ["compress", "cache"],
        },
        {
          id: "index",
          title: overlays.mode === "hca" ? "全部压缩 KV 直接可见（无 Indexer）" : "独立索引投影与稀疏筛选",
          subtitle:
            overlays.mode === "hca"
              ? "大步长压缩条目数量足够少，主注意力直接读取全部压缩 KV"
              : "从压缩 Latent 独立投影索引 Key 并挑选 Top-K 条目",
          formula:
            overlays.mode === "hca"
              ? "\\mathrm{KV} = [\\mathrm{KV}_{\\mathrm{win}}, \\mathrm{KV}_{\\mathrm{all}}]"
              : "k_I = W_k Z,\\quad \\mathcal{I} = \\operatorname{TopK}(s)",
          summary:
            "CSA 通过独立索引分支筛选相关压缩条目；HCA 以更大步长压缩后直接读取全部压缩 KV，省去索引计算。",
          plainHint:
            overlays.mode === "hca"
              ? "经过大步长分层压缩后，剩余条目数已足够少，主注意力可直接读取全部条目而无需 Indexer。"
              : "为每条压缩 KV 投影独立索引 Key，快速选出最相关的 Top-K 条目送入主注意力。",
          supportsPhase: true,
          opIds: ["index-key", "index-score", "topk", "visible"],
        },
        {
          id: "joint",
          title: "局部滑窗 + 压缩 KV + Sink 联合 Softmax",
          subtitle: "将局部滑窗、压缩 KV 与可学习 Attention Sink 纳入统一归一化",
          formula:
            "a_{ij} = \\frac{\\exp(s_{ij})}{\\exp(b_i) + \\sum_{u \\in W \\cup \\mathcal{I}} \\exp(s_{iu})}",
          summary:
            "调节 Sink 偏置观察注意力权重如何在局部滑窗、压缩 KV 与无对应 Value 的 Sink 之间重新分配。",
          plainHint: "将局部滑窗 KV、压缩 KV 与可学习的 Attention Sink 放在同一次 Softmax 中统一归一化。",
          supportsPhase: true,
          opIds: ["kv", "attn-score", "sink", "softmax", "reduce"],
        },
        {
          id: "inverse",
          title: "Inverse RoPE 与输出投影",
          subtitle: "对合并 KV 中的 RoPE 维度施加 R_t^{-1} 还原内容坐标",
          formula: "O = R_t^{-1}(A V),\\quad y = W_O O",
          summary:
            "当 K 与 V 共享带 RoPE 的压缩表示时，注意力加权后仅对 RoPE 维度执行 Inverse RoPE，其余维度保持不变。",
          plainHint:
            "由于共享缓存携带了 RoPE 位置旋转，加权聚合后需对 RoPE 维度施加 Inverse RoPE 还原坐标系。",
          supportsPhase: false,
          opIds: ["inverse", "wo-a", "out"],
        },
      ]

    case "swa":
      return [
        {
          id: "window",
          title: "因果滑动窗口与有效视野",
          subtitle: "每个 Q 仅关注最近 W 个因果可见位置",
          formula: "W_t = [\\max(0, t - W + 1),\\; t]",
          summary:
            "无论上下文增长到多长，单层只保留和读取长度不超过 W 的最近历史，KV Cache 复杂度保持 O(W)。",
          plainHint: "只读取最近 W 个 Token，更早历史不再保留，因此单层读取长度与显存上限保持固定。",
          supportsPhase: true,
          opIds: ["window", "kv", "kvproj", "kvnorm", "kv-rope"],
        },
        {
          id: "ring",
          title: "定长 Ring Buffer 循环覆写",
          subtitle: "Slot 按 t mod W 循环复用，旧 Token t - W 被原地覆盖",
          formula: "\\mathrm{slot}(t) = t \\bmod W,\\quad \\mathrm{evict}(t) = t - W",
          summary: "切换当前位置跨越窗口边界 W，查看 Ring Buffer 如何在 O(W) 定长空间内覆写最旧历史。",
          plainHint: "使用长度为 W 的 Ring Buffer 存储最近 KV，每写入一个新 Token 即覆盖最旧 Slot。",
          supportsPhase: false,
          opIds: ["cache", "context"],
        },
        {
          id: "sink",
          title: "Window + Attention Sink 联合归一化",
          subtitle: "当窗口内缺少强相关 Token 时由可学习 Sink 吸收多余权重",
          formula: "p_j = \\frac{\\exp(s_j)}{\\exp(b) + \\sum_{u \\in W_t} \\exp(s_u)}",
          summary:
            "Sink 参与 Softmax 分母归一化但不贡献 Value，避免窗口滑出起始 Token 后注意力被迫过度集中于噪声 Token。",
          plainHint:
            "当窗口内没有明显相关 Token 时，可学习的 Attention Sink 会吸收多余权重，避免权重集中到无关 Token。",
          supportsPhase: true,
          opIds: ["attn-score", "sink", "softmax", "reduce", "inverse", "wo-a", "out"],
        },
      ]

    case "csa2":
      return [
        {
          id: "owner",
          title: "源层全局 KV 与块级候选池",
          subtitle: "源层执行全量打分、自身 Top-K 并按块最大值生成候选池",
          formula:
            "m_b = \\max_{j \\in B_b} s_j^{(\\mathrm{owner})},\\quad P = \\bigcup_{b \\in \\operatorname{TopB}(m)} B_b",
          summary:
            "源层不仅产出可供后续层复用的全局 KV，还将高分块作为候选池，使未被源层选中的同块位置得以保留。",
          plainHint: "源层负责计算全局 KV 并完成全量打分，同时将高分块组成候选池供后续层复用与 Reindex。",
          supportsPhase: false,
          opIds: [
            "compress",
            "cache",
            "wk",
            "index-key",
            "index-q",
            "index-weights",
            "index-score",
            "blocks",
          ],
        },
        {
          id: "reindex",
          title: "Reindex 层在候选池内重算 Top-K",
          subtitle: "仅对候选池内位置重算索引分数，选出本层专属的高相关位置",
          formula: "\\mathcal{I}^{(\\mathrm{re})} = \\operatorname{TopK}_{j \\in P}(s_j^{(\\mathrm{re})})",
          summary:
            "无需重扫全历史，Reindex 层只对候选池内位置重新打分，即可选中源层 Top-K 未包含但对本层重要的同块位置。",
          plainHint:
            "Reindex 层无需重新扫描全部历史，只在候选池内重新打分，即可重新选中对本层重要的同块位置。",
          supportsPhase: false,
          opIds: ["candidates", "topk"],
        },
        {
          id: "reuse",
          title: "复用层共享 KV / 索引与独立主 Q",
          subtitle: "零索引开销复用上游位置集合，但用独立主 Q 计算全新注意力权重",
          formula:
            "\\mathcal{I}^{(\\mathrm{reuse})} = \\mathcal{I}^{(\\mathrm{re})},\\quad A^{(\\mathrm{reuse})} = \\operatorname{softmax}(Q^{(\\mathrm{reuse})} K_{\\mathcal{I}}^\\top)",
          summary:
            "对比 Reindex 层与复用层：两者读取相同的稀疏索引与共享全局 KV，但因主 Q 权重独立而产生不同的权重分布。",
          plainHint:
            "复用层跳过索引计算，直接沿用上游位置集合和共享 KV，再用本层独立的 Q 算出新的注意力权重。",
          supportsPhase: false,
          opIds: ["visible", "latent", "qnorm", "qproj", "q"],
        },
        {
          id: "joint",
          title: "局部滑窗 + 全局稀疏 + Sink 联合注意力",
          subtitle: "本层独立滑窗与共享全局 KV 经单次联合 Softmax 融合",
          formula:
            "a_{ij} = \\frac{\\exp(s_{ij})}{\\exp(b_i) + \\sum_{u \\in W \\cup \\mathcal{I}} \\exp(s_{iu})}",
          summary:
            "每层保留各自独立的局部滑窗 KV，与共享全局 KV 及 Attention Sink 在同一次 Softmax 中联合竞争。",
          plainHint: "每层保留各自的局部滑窗 KV，与跨层共享的全局 KV 及 Attention Sink 一起做联合 Softmax。",
          supportsPhase: true,
          opIds: ["kv", "attn-score", "sink", "softmax", "reduce"],
        },
        {
          id: "inverse",
          title: "Inverse RoPE 与分组低秩输出投影",
          subtitle: "对共享 KV 输出执行 Inverse RoPE 并经分组 W_{o,a} / W_{o,b} 投影回主干",
          formula:
            "O = R_t^{-1}(A V),\\quad u_g = W_{o,a}^{(g)}\\operatorname{vec}(O_g),\\quad y = W_{o,b}[u_1;\\ldots;u_G]",
          summary:
            "在输出端先对 RoPE 维度施加 Inverse RoPE 还原坐标系，再通过分组低秩输出矩阵映射回隐藏维度。",
          plainHint: "输出前对 RoPE 维度执行 Inverse RoPE 还原坐标系，再经分组低秩输出投影回到隐藏维度。",
          supportsPhase: false,
          opIds: ["inverse", "wo-a", "out"],
        },
      ]
  }
}

export function buildLesson(m: Model, l: Layer, scene: SceneId): LabLesson {
  const meta = SCENE_MAP[scene]
  const overlays = buildOverlays(m, l)
  const steps = stepsForScene(scene, overlays)
  return {
    scene,
    meta,
    m,
    l,
    steps,
    overlays,
    title: meta.title,
    subtitle: meta.subtitle,
  }
}

export function stageIndexForOp(lesson: LabLesson, opId: string): number {
  const idx = lesson.steps.findIndex((s) => s.opIds.includes(opId))
  return idx >= 0 ? idx : 0
}

export type LabState = {
  experiment: boolean
  sharedKV: boolean
  scene: SceneId
  // An omitted stage opens the complete diagram. Explicit indices start at zero.
  stage: number | null
  free: boolean
  query: number
  head: number
  decode: boolean
  scaled: boolean
  rope: boolean
  coupledRope: boolean
  channelDecay: boolean
  meanPool: boolean
  sinkBias: number
  contextLen: number
  freqIdx: number
  keyPos: number
  kvGroups: number | null
}

const DEFAULT_QUERY = 4
const DEFAULT_CONTEXT = 8192
const DEFAULT_SINK_BIAS = 0.5
const DEFAULT_KEY_POS = 1
const PREFILL_DEFAULT_SCENES = new Set<SceneId>(["dense", "rope", "heads", "delta"])

function defaultDecodeFor(scene: SceneId, free: boolean): boolean {
  return !(free && PREFILL_DEFAULT_SCENES.has(scene))
}

function defaultQueryFor(scene: SceneId): number {
  return scene === "dense" ? 5 : DEFAULT_QUERY
}

export function defaultLabState(scene: SceneId, _m: Model, l: Layer, free: boolean): LabState {
  return {
    scene,
    stage: null,
    experiment: false,
    sharedKV: false,
    free,
    query: defaultQueryFor(scene),
    head: 0,
    decode: defaultDecodeFor(scene, free),
    scaled: true,
    rope: true,
    coupledRope: false,
    channelDecay: l.attention === "KDA",
    meanPool: false,
    sinkBias: DEFAULT_SINK_BIAS,
    contextLen: DEFAULT_CONTEXT,
    freqIdx: 0,
    keyPos: DEFAULT_KEY_POS,
    kvGroups: null,
  }
}

function isSceneId(v: string): v is SceneId {
  return Object.hasOwn(SCENE_MAP, v)
}

function parseIntClamped(raw: string | null, min: number, max: number, def: number): number {
  if (raw === null || !/^-?\d+$/.test(raw)) return def
  const n = Number(raw)
  return Number.isSafeInteger(n) ? Math.max(min, Math.min(max, n)) : def
}

function parseFloatClamped(raw: string | null, min: number, max: number, def: number): number {
  if (raw === null || raw === "") return def
  const n = Number(raw)
  return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : def
}

export function parseLabRoute(
  models: Model[],
  hash: string,
): { lab: LabState; model: Model; layer: Layer; op: string } | null {
  const [path, queryStr] = hash.split("?")
  const parts = path.split("/")
  if (parts[1] !== "lab") return null

  const params = new URLSearchParams(queryStr)
  const seg2 = parts[2] ?? ""
  const seg3 = parts[3] ?? ""
  const seg4 = parts[4] ?? ""

  // A shared link may request a different scene from the named layer. Keep the
  // requested demonstration without attributing its shapes to an incompatible layer.
  const requestedModel = seg3 === "layer" ? models.find((m) => m.id === seg2) : undefined
  const requestedLayer = requestedModel?.layers[/^\d+$/.test(seg4) ? Number(seg4) : 0]
  const requestedScene = seg3 === "layer" ? (params.get("scene") ?? "") : seg2
  const actualScene = requestedLayer && sceneForLayer(requestedLayer)
  const scene = isSceneId(requestedScene) ? requestedScene : (actualScene ?? "dense")
  const binding = requestedModel && requestedLayer && actualScene === scene
  const free = !binding
  const { m: model, l: layer } = binding
    ? { m: requestedModel, l: requestedLayer }
    : defaultModelForScene(models, scene)
  const base = defaultLabState(scene, model, layer, free)

  // The flow and the explanatory lesson have different steps. Resolve the upper bound against the rendered flow.
  const rawStage = params.get("stage")
  const stage =
    rawStage !== null && /^\d+$/.test(rawStage) && Number.isSafeInteger(Number(rawStage))
      ? Number(rawStage)
      : base.stage
  const query = parseIntClamped(params.get("q"), 0, 5, base.query)
  const head = parseIntClamped(params.get("h"), 0, 1, base.head)
  const phaseParam = params.get("phase")
  const decode = phaseParam === "prefill" ? false : phaseParam === "decode" ? true : base.decode
  const scaled = params.get("scaled") === "0" ? false : base.scaled
  const rope = params.get("rope") === "0" ? false : base.rope
  const coupledRope = params.get("cr") === "1" ? true : base.coupledRope
  const cdParam = params.get("cd")
  const channelDecay = cdParam === "1" ? true : cdParam === "0" ? false : base.channelDecay
  const meanPool = params.get("mp") === "1" ? true : base.meanPool
  const sinkBias = parseFloatClamped(params.get("sb"), -4, 6, base.sinkBias)
  const contextLen = parseIntClamped(params.get("ctx"), 1, model.context, base.contextLen)
  const freqIdx = parseIntClamped(params.get("freq"), 0, 3, base.freqIdx)
  const keyPos = parseIntClamped(params.get("kp"), 0, 5, base.keyPos)
  const kvgRaw = params.get("kvg")
  const kvGroups =
    free && scene === "heads" && kvgRaw !== null && /^\d+$/.test(kvgRaw)
      ? Math.max(1, Math.min(model.heads, Number(kvgRaw)))
      : null

  const opRaw = params.get("op") ?? ""
  const op = /^[\w-]{1,32}$/.test(opRaw) ? opRaw : ""

  return {
    lab: {
      scene,
      stage,
      experiment: !op && params.get("experiment") === "1",
      sharedKV: scene === "heads" && params.get("share") === "1",
      free,
      query,
      head,
      decode,
      scaled,
      rope,
      coupledRope,
      channelDecay,
      meanPool,
      sinkBias,
      contextLen,
      freqIdx,
      keyPos,
      kvGroups,
    },
    model,
    layer,
    op,
  }
}

export function buildLabHref(lab: LabState, modelId: string, layerIdx: number, op = "", group = 0): string {
  const base = lab.free ? `#/lab/${lab.scene}` : `#/lab/${modelId}/layer/${layerIdx}`
  const query = new URLSearchParams()

  if (lab.experiment && !op) query.set("experiment", "1")
  if (lab.scene === "heads" && lab.sharedKV) query.set("share", "1")
  if (!lab.free) query.set("scene", lab.scene)
  if (!lab.free && lab.scene === "heads" && group) query.set("group", String(group))
  if (lab.stage !== null) query.set("stage", String(lab.stage))
  if (lab.query !== defaultQueryFor(lab.scene)) query.set("q", String(lab.query))
  if (lab.head !== 0) query.set("h", String(lab.head))
  if (lab.decode !== defaultDecodeFor(lab.scene, lab.free)) {
    query.set("phase", lab.decode ? "decode" : "prefill")
  }
  if (!lab.scaled) query.set("scaled", "0")
  if (!lab.rope) query.set("rope", "0")
  if (lab.coupledRope) query.set("cr", "1")
  if (lab.scene === "delta") query.set("cd", lab.channelDecay ? "1" : "0")
  if (lab.meanPool) query.set("mp", "1")
  if (Math.abs(lab.sinkBias - DEFAULT_SINK_BIAS) > 1e-6) {
    query.set("sb", String(Math.round(lab.sinkBias * 100) / 100))
  }
  if (lab.contextLen !== DEFAULT_CONTEXT) query.set("ctx", String(lab.contextLen))
  if (lab.freqIdx !== 0) query.set("freq", String(lab.freqIdx))
  if (lab.keyPos !== DEFAULT_KEY_POS) query.set("kp", String(lab.keyPos))
  if (lab.kvGroups !== null) query.set("kvg", String(lab.kvGroups))
  if (op) query.set("op", op)

  return query.size ? `${base}?${query}` : base
}
