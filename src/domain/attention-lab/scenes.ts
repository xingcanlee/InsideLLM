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
    summary: "从最小张量逐元素推演注意力全链路，并演示 FlashAttention 分块 Online Softmax 的数学等价性。",
    attentions: [],
  },
  {
    id: "rope",
    group: "foundation",
    title: "RoPE 旋转位置编码",
    shortTitle: "RoPE 几何",
    subtitle: "二维复平面旋转、相对位置不变性与多频长程衰减",
    badge: "位置编码",
    summary: "可视化查询与键向量在不同频率平面上的旋转角度，验证点积仅依赖相对位移 m - n。",
    attentions: [],
  },
  {
    id: "heads",
    group: "foundation",
    title: "多头分组注意力 (MHA / GQA / MQA)",
    shortTitle: "MHA / GQA",
    subtitle: "查询头与键值头分组共享、QK 归一化与输出门控",
    badge: "GQA",
    summary: "动态切换 KV 分组数，对比 MHA、GQA 与 MQA 的显存占用与各查询头的注意力分化。",
    attentions: ["GQA"],
  },
  {
    id: "swa",
    group: "explicit_kv",
    title: "滑动窗口注意力与 Ring Buffer",
    shortTitle: "SWA / 滑窗",
    subtitle: "定长因果窗口、环形缓存覆写与 Attention Sink",
    badge: "SWA",
    summary: "将显存与读取开销锁定在固定窗口 W 内，借助可学习 Sink 分数稳定局部 Softmax 分布。",
    attentions: ["SWA"],
  },
  {
    id: "mla",
    group: "explicit_kv",
    title: "多头潜变量注意力 (MLA)",
    shortTitle: "MLA 潜变量",
    subtitle: "低秩 KV 压缩缓存、矩阵吸收等价性与解耦位置分支",
    badge: "MLA",
    summary: "仅缓存低秩压缩潜变量 c_t，推导解码阶段权重吸收的严格等价性及为何必须解耦 RoPE。",
    attentions: ["MLA"],
  },
  {
    id: "dsa",
    group: "explicit_kv",
    title: "动态稀疏注意力 (DSA)",
    shortTitle: "DSA 索引",
    subtitle: "轻量 ReLU 索引器、Top-K 稀疏收集、跨层索引复用与循环双轮",
    badge: "DSA",
    summary:
      "用轻量索引头筛选历史 Top-K 位置，在 MLA 潜变量上执行稀疏主注意力，支持 IndexPool 与双轮联合打分。",
    attentions: ["DSA"],
  },
  {
    id: "blocks",
    group: "explicit_kv",
    title: "块级稀疏注意力 (MSA / QSA)",
    shortTitle: "MSA / QSA",
    subtitle: "块内最大值打分、压缩索引键与局部尾块展开",
    badge: "块稀疏",
    summary:
      "以固定块为粒度做稀疏粗筛：MSA 对块内 Token 取最大值，QSA 将完整块压缩为单个索引键并直通未完成尾块。",
    attentions: ["MSA", "QSA"],
  },
  {
    id: "compression",
    group: "explicit_kv",
    title: "压缩与分层长程注意力 (CSA / HCA)",
    shortTitle: "CSA / HCA",
    subtitle: "步长压缩、逐通道门控池化、联合 Softmax 与逆旋转",
    badge: "CSA / HCA",
    summary:
      "将历史 Token 压缩为低密度长程槽，配合本地窗口与 Attention Sink 联合归一化，并在输出前执行逆旋转。",
    attentions: ["CSA", "HCA"],
  },
  {
    id: "csa2",
    group: "explicit_kv",
    title: "CSA2 跨层共享与候选池重筛",
    shortTitle: "CSA2 候选池",
    subtitle: "源层长程 KV 发布、块级候选池、重筛层二次 Top-K 与复用层独立主 Q",
    badge: "CSA2",
    summary: "跨层解耦 KV 生成、索引筛选与主注意力读取：源层生成块级候选池，重筛层仅在候选池内重算 Top-K。",
    attentions: ["CSA2"],
  },
  {
    id: "delta",
    group: "recurrent_state",
    title: "线性注意力与门控 Delta 规则 (GDN / KDA)",
    shortTitle: "GDN / KDA",
    subtitle: "矩阵结合律、标量与逐通道遗忘衰减、Delta 误差修正状态机",
    badge: "线性状态",
    summary: "利用矩阵乘法结合律将 KV 历史折叠为定长递归状态 S_t，对比标量衰减 (GDN) 与逐通道衰减 (KDA)。",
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
          subtitle: "将输入隐状态映射为查询、键与值向量",
          formula: "Q = X W_Q,\\quad K = X W_K,\\quad V = X W_V",
          summary:
            "Prefill 阶段对全序列并行投影；Decode 阶段仅对当前新 Token 投影 Q，历史 K/V 直接从 KV Cache 读取。",
          plainHint:
            "把每个词的向量分别复制并改造成三份角色：用来提问的 Q、贴在身上供检索的标签 K，以及真正要传递的内容 V。",
          supportsPhase: true,
          opIds: ["norm", "Qproj", "Kproj", "Vproj", "q", "kv", "v"],
        },
        {
          id: "score",
          title: "点积打分与缩放",
          subtitle: "度量查询与各历史键的相似度并按维度平方根缩放",
          formula: "S_{ij} = \\frac{q_i \\cdot k_j}{\\sqrt{d_h}}",
          summary: "将点积除以头维度的平方根，避免分数随维度增大而过度分散，使 Softmax 不易饱和。",
          plainHint:
            "用当前词的 Q 去和前面每个词的 K 做配对打分，再除以维度的平方根，避免分数太大导致后面一家独大。",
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
          plainHint: "先遮住后面的未来词不让偷看，再把所有可见词的打分换算成加起来等于 100% 的注意力比例。",
          supportsPhase: true,
          opIds: ["softmax"],
        },
        {
          id: "weighted",
          title: "加权融合与输出",
          subtitle: "按注意力权重聚合值向量并拼接所有头投影回隐藏维",
          formula: "O = A V,\\quad Y = \\operatorname{Concat}(O_1,\\ldots,O_H) W_O",
          summary: "每个位置的输出是可见值向量的加权和。将各头的结果拼接后，通过输出投影送回主干。",
          plainHint:
            "按刚算出的百分比把前面各词的内容 V 混合起来，再把多个视角的结果拼到一起，形成这个词的新理解。",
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
          summary: "查询和键分别按各自的位置旋转。旋转角随位置变化，向量长度保持不变。",
          plainHint:
            "模型给不同位置的词加上旋转角度——越靠后的词转得越多，就像给每个词戴上一块指针角度不同的手表。",
          supportsPhase: false,
          opIds: ["q", "kv", "kv-rope"],
        },
        {
          id: "relative",
          title: "相对位置不变性",
          subtitle: "正交旋转的内积只依赖相对位移 m - n",
          formula: "(R_{m\\theta}q)^\\top (R_{n\\theta}k) = q^\\top R_{(n-m)\\theta} k",
          summary: "将查询位置与键位置同步平移 +1，绝对旋转角均改变，但夹角与点积严格保持恒等。",
          plainHint:
            "同时把两个词往后平移相同步数，它们的夹角和相关性分数纹丝不动——决定注意力的是相对距离，而不是绝对页码。",
          supportsPhase: false,
          opIds: ["attn-score"],
        },
        {
          id: "freqs",
          title: "多频旋转与长程衰减",
          subtitle: "高频捕捉近距局部语法，低频承载远距语义关联",
          formula: "\\theta_k = \\mathrm{base}^{-2k/d},\\quad \\Delta\\phi_k = (m-n)\\theta_k",
          summary: "切换不同频段观察旋转速率变化；多频分量叠加后自然形成随距离递增的平滑衰减特性。",
          plainHint:
            "高频率的指针转得快，专门盯着相邻词的语法关系；低频率的指针转得慢，用来把隔得很远的语义联系起来。",
          supportsPhase: false,
          opIds: ["q-nope"],
        },
      ]

    case "heads":
      return [
        {
          id: "grouping",
          title: "MHA / GQA / MQA 头分组",
          subtitle: "多个查询头共享同一组 KV 头以成倍压缩 KV Cache",
          formula: "K_h = K_{\\lfloor h / G \\rfloor},\\quad V_h = V_{\\lfloor h / G \\rfloor}",
          summary: "同一组的查询头共享 K 和 V，各自使用独立的查询投影。调整 KV 组数可以观察共享范围的变化。",
          plainHint:
            "多个提问视角（Q）可以共用同一份档案（K 和 V），既保留不同的关注重点，又能把缓存显存直接省掉好几倍。",
          supportsPhase: true,
          opIds: ["norm", "Qproj", "Kproj", "Vproj", "q", "kv", "v"],
        },
        {
          id: "qk",
          title: "QK 归一化与分组打分",
          subtitle: "逐头或跨头 RMSNorm 稳定注意力 Logits 尺度",
          formula:
            "S^{(h)}_{ij} = \\frac{\\operatorname{Norm}(q^{(h)}_i)\\cdot\\operatorname{Norm}(k^{(g)}_j)}{\\sqrt{d_h}}",
          summary: "即使共享相同的 K/V 缓存，不同查询头仍通过各自的 Q 权重关注完全不同的历史位置。",
          plainHint:
            "先给 Q 和 K 做一次长度拉齐，再各自打分——就算共用同一份 K/V，不同注意力头看重的词也完全不同。",
          supportsPhase: true,
          opIds: ["Qnorm", "Knorm", "attn-score", "softmax"],
        },
        {
          id: "out",
          title: "多头拼接、输出门控与投影",
          subtitle: "汇总各查询头读出结果并可选施加逐通道 Sigmoid 门控",
          formula: overlays.outputGate
            ? "y_i = W_O\\big(\\sigma(W_g h_i) \\odot \\operatorname{Concat}_h(O^{(h)}_i)\\big)"
            : "y_i = W_O\\operatorname{Concat}_h(O^{(h)}_i)",
          summary: "多头输出沿特征维拼接；在门控架构中，独立门控分支按通道调制注意力输出后再投影回残差流。",
          plainHint:
            "把所有注意力头收集到的信息拼在一起，再按需通过一道开关门过滤掉噪声，最后汇总回模型主干。",
          supportsPhase: true,
          opIds: ["reduce", "output-gate", "gate", "out"],
        },
      ]

    case "mla":
      return [
        {
          id: "compress",
          title: "低秩 KV 潜变量压缩",
          subtitle: "只缓存低秩潜变量 c_t 而非逐头展开的 K / V",
          formula: "c_t = \\operatorname{Norm}(W_{DKV} h_t) \\in \\mathbb{R}^{d_c}",
          summary: "下投影将历史信息压缩到低维潜空间，减少每个 Token 的 KV 缓存占用。",
          plainHint:
            "不再把所有头的 K 和 V 原封不动全存下来，而是先压成一条很短的“浓缩摘要”放进缓存，大幅节省显存。",
          supportsPhase: true,
          opIds: ["norm", "latent", "kv"],
        },
        {
          id: "absorb",
          title: "矩阵吸收等价性",
          subtitle: "解码阶段将上投影矩阵吸收到查询侧避免显式还原 K",
          formula: "q_C (c U_K)^\\top = (q_C U_K^\\top) c^\\top",
          summary: "对比展开路径与吸收路径：两者输出在数值精度内严格相等，但吸收路径无需在显存中物化高维 K。",
          plainHint:
            "生成新词时不用把浓缩摘要重新展开成巨大的 K，直接把展开矩阵提前合并进提问向量 Q，算出来的结果完全等价。",
          supportsPhase: true,
          opIds: ["q", "q-nope", "attn-score", "softmax"],
        },
        {
          id: "decoupled",
          title: overlays.noPE ? "共享无旋转分支 (NoPE)" : "解耦 RoPE 位置分支",
          subtitle: overlays.noPE
            ? "以共享无旋转键补充位置容量，保持吸收等价性"
            : "为何不能把 RoPE 直接耦合到内容键上",
          formula: overlays.noPE
            ? "S_{ij} = \\frac{q_{C,i} U_K^\\top c_j^\\top + q_{S,i} k_{S,j}^\\top}{\\sqrt{d}}"
            : "S_{ij} = \\frac{q_{C,i} U_K^\\top c_j^\\top + \\operatorname{RoPE}(q_{R,i})\\cdot\\operatorname{RoPE}(k_{R,j})}{\\sqrt{d_C + d_R}}",
          summary:
            "在耦合 RoPE 的反例中，旋转取决于历史位置，无法把整个键上投影提前吸收到查询投影中。解耦后，内容分支可以单独吸收。",
          plainHint: overlays.noPE
            ? "用一条独立的无旋转共享分支补充位置线索，既不破坏浓缩摘要的数学合并，又能稳定捕捉长距关系。"
            : "如果直接给内容加上位置旋转，就会挡住矩阵合并；所以必须把位置信息单独拆出来算，再和内容分相加。",
          supportsPhase: false,
          opIds: ["kv-rope", "q-nope"],
        },
        {
          id: "output",
          title: "潜变量聚合与值空间恢复",
          subtitle: "先按注意力权重聚合低秩潜变量，再映射回值空间与残差维",
          formula: "O = (A C) U_V = A (C U_V)",
          summary: "值侧的上投影可以放在加权求和后执行，或与输出投影合并。解码时无需缓存各头展开后的值向量。",
          plainHint:
            "同样地，先按注意力比例把浓缩摘要混好，最后再一次性还原成完整特征，全程都不需要存庞大的 V 缓存。",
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
          summary: "左侧逐个与历史键计算点积。右侧先把历史键和值累积成固定大小的状态矩阵，再用查询向量读取。",
          plainHint:
            "去掉 Softmax 后改变乘法顺序，就能把无限变长的历史对话，压缩进一张尺寸永远不变的记忆表里。",
          supportsPhase: false,
          opIds: ["proj", "conv"],
        },
        {
          id: "decay",
          title: "门控遗忘衰减 (GDN vs KDA)",
          subtitle: "标量整体遗忘与逐键通道独立遗忘的显式对比",
          formula: overlays.channelDecay
            ? "\\bar{S}_t = \\operatorname{diag}(\\alpha_t) S_{t-1},\\quad \\alpha_t \\in (0,1)^{d_k}"
            : "\\bar{S}_t = \\alpha_t S_{t-1},\\quad \\alpha_t \\in (0,1)",
          summary: "GDN 在同一头内对整张状态矩阵使用相同的衰减系数。KDA 为每个键通道分别学习衰减系数。",
          plainHint: overlays.channelDecay
            ? "记新内容之前先按比例忘掉一部分旧记忆：这里给每个特征通道都配了独立的遗忘旋钮，该留的留、该忘的忘。"
            : "记新内容之前先整体淡化一部分旧记忆，腾出容量给新词；拖动旋钮可以看到旧信息如何随步数衰减。",
          supportsPhase: false,
          opIds: ["gates", "state"],
        },
        {
          id: "delta",
          title: "Delta 规则误差修正",
          subtitle: "先从旧状态读出预测值，再仅写入残差误差",
          formula: "S_t = \\bar{S}_t + \\beta_t k_t (v_t - \\bar{S}_t^\\top k_t)^\\top",
          summary:
            "先用当前键从衰减后的状态读出预测值，再按步长写入目标值与预测值的差，减少对已有记忆的重复写入。",
          plainHint:
            "写新记忆前先查一下表里原本记着什么，只把“新信息和旧记忆的差值”补写进去，避免重复写入把表塞爆。",
          supportsPhase: false,
          opIds: ["delta"],
        },
        {
          id: "readout",
          title: "状态读出与输出门控",
          subtitle: "以当前查询读出压缩记忆并经归一化与门控写回",
          formula:
            "o_t = S_t^\\top q_t,\\quad y_t = W_O\\big(\\operatorname{Gate}(\\operatorname{Norm}(o_t))\\big)",
          summary: "每步解码仅读写 O(1) 固定大小状态矩阵，显存与单步延迟不再随上下文长度线性膨胀。",
          plainHint: "每次生成新词只需查询这张固定大小的记忆表，不管对话多长，显存占用和每步耗时都保持不变。",
          supportsPhase: false,
          opIds: ["gate", "z", "out"],
        },
      ]

    case "dsa": {
      const steps: LabStep[] = [
        {
          id: "indexer",
          title: overlays.indexPool ? "IndexPool 池化与索引打分" : "轻量 ReLU 索引器打分",
          subtitle: "对各索引头的点积应用 ReLU，再按头加权求和",
          formula: "I_j = \\sum_{h=1}^{H_I} w_h \\operatorname{ReLU}(q_h^I \\cdot k_j^I)",
          summary: "索引器先为候选位置打分并筛选，主注意力再对入选位置独立计算注意力权重。",
          plainHint:
            "文章太长全看一遍太慢，先派一个超轻量的快速目录员给每个历史词打个粗分，快速圈出可能相关的位置。",
          supportsPhase: true,
          opIds: ["index-key", "index-norm", "index-weights", "index-score", "pool"],
        },
        {
          id: "topk",
          title: "Top-K 稀疏收集与跨层复用",
          subtitle: "仅收集分数最高的 K 个历史潜变量位置",
          formula: "\\mathcal{I} = \\operatorname{TopK}(I, K),\\quad C_{\\mathcal{I}} = C[\\mathcal{I}]",
          summary:
            overlays.reuseIndex !== null
              ? `本层跳过重复索引打分，直接复用 L${overlays.reuseIndex} 选出的 Top-K 索引集合，再结合本层独立 KV 潜变量计算。`
              : "所有主注意力头共享同一组稀疏索引位置，只需从 MLA 潜变量缓存中收集至多 K 个槽位。",
          plainHint:
            overlays.reuseIndex !== null
              ? "这一层直接借用前面层挑好的重点位置清单，省去重复翻目录的开销，再读取本层自己的浓缩缓存。"
              : "只从成千上万个历史词里挑出分数最高的 K 个重点位置，剩下的直接跳过不读，大幅减少计算量。",
          supportsPhase: true,
          opIds: ["topk", "expand", "saved"],
        },
        {
          id: "main",
          title: "稀疏主注意力与多头分化",
          subtitle: "共享同一稀疏集合但各主头计算截然不同的注意力权重",
          formula: overlays.gatedMLA
            ? "y = W_O\\big(\\sigma(W_g h) \\odot \\operatorname{MLA}_{\\mathcal{I}, b}(Q, C_{\\mathcal{I}})\\big)"
            : "O^{(h)} = \\operatorname{softmax}\\!\\left(\\frac{q^{(h)} K_{\\mathcal{I}}^\\top}{\\sqrt{d}}\\right) V_{\\mathcal{I}}",
          summary:
            "索引集合跨头共享，但每个主头拥有独立的 Q 投影，因而在同一组稀疏位置上产生完全不同的概率分布。",
          plainHint:
            "所有注意力头都只看挑出来的这几个重点词，但每个头有自己的提问方式，所以对同一个词给出的权重各不相同。",
          supportsPhase: true,
          opIds: ["q", "q-nope", "kv", "attn-score", "softmax", "sink", "reduce", "output-gate", "out"],
        },
      ]
      if (overlays.inLoop) {
        steps.push({
          id: "loop",
          title: "双轮循环联合打分",
          subtitle: "第二轮复用首轮 Top-K 稀疏 KV 并与本轮局部滑窗联合归一化",
          formula:
            "y_2 = \\operatorname{Attn}\\big(Q_2, [K_1[\\mathcal{I}]; K_{2,W}], [V_1[\\mathcal{I}]; V_{2,W}]\\big)",
          summary:
            "循环块第二轮不重算索引器，而是用新查询同时对首轮稀疏位置和本轮局部窗口做单次联合 Softmax。",
          plainHint:
            "第二轮思考时不用再翻一遍目录，而是把第一轮挑出的远距重点和刚刚读到的近处窗口合在一起做一次打分。",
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
          title: overlays.mode === "qsa" ? "块压缩索引键与块打分 (QSA)" : "逐 Token 打分与块内最大值 (MSA)",
          subtitle:
            overlays.mode === "qsa"
              ? "将每个完整历史块压缩为单个索引键再打分"
              : "每个块取块内最大相关性分数作为块级评分",
          formula:
            overlays.mode === "qsa"
              ? "k_b^I = \\operatorname{Compress}(k_{t \\in b}^I),\\quad s_b = \\operatorname{ReLU}(q^I \\cdot k_b^I)"
              : "s_b = \\max_{t \\in b} \\operatorname{ReLU}(q^I \\cdot k_t^I)",
          summary:
            "通过切换 MSA 与 QSA 模式对比两种块级索引策略：MSA 取块内最大值，QSA 先压缩块键减少索引比对次数。",
          plainHint:
            overlays.mode === "qsa"
              ? "先把连续的词打包成一个个小块并提炼出块标签，直接拿当前词和块标签比对，一次就能筛选一整段。"
              : "把历史分成连续的小块，先给每个词打分，再挑出每块里的最高分当代表，快速找出最值得细看的段落。",
          supportsPhase: true,
          opIds: ["index-q", "index-key", "index-score"],
        },
        {
          id: "block-select",
          title: "Top-B 块选择与局部展开",
          subtitle: "选中最高分历史块并强制保留当前局部/未完成尾块",
          formula: "\\mathcal{I} = \\bigcup_{b \\in \\operatorname{TopB}(s)} b \\cup T_{\\mathrm{local}}",
          summary:
            "块级预算控制读取的连续内存块数量，同时将当前局部块或未填满尾块直接并入可见集合以保证近距完整度。",
          plainHint:
            "选出得分最高的几个历史块，同时强行把眼前刚刚读过的局部内容也留下来，保证远近上下文都不丢。",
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
          summary:
            "主注意力在选中的连续块上保持硬件友好的访存局部性，各查询头共享 KV 分组并输出差异化聚合结果。",
          plainHint: "把选中的连续块展开后做正式注意力计算——因为数据是按块连续存放的，硬件读取起来非常高效。",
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
            "对比门控池化与均值池化：每个特征通道独立分配 Softmax 权重，避免重要信息被组内噪声 token 稀释。",
          plainHint:
            "把较早的历史词分成小组，由门控自动决定每个词该保留多少权重，把一大段旧内容浓缩成一个精华槽位。",
          supportsPhase: true,
          opIds: ["compress", "cache"],
        },
        {
          id: "index",
          title: overlays.mode === "hca" ? "全槽直接可见（无索引器）" : "独立索引投影与稀疏槽选择",
          subtitle:
            overlays.mode === "hca"
              ? "分层大步长压缩槽数量已足够精简，主注意力直接读取全部槽"
              : "从压缩潜变量独立投影索引键并挑选 Top-K 长程槽",
          formula:
            overlays.mode === "hca"
              ? "\\mathrm{KV} = [\\mathrm{KV}_{\\mathrm{win}}, \\mathrm{KV}_{\\mathrm{all}}]"
              : "k_I = W_k Z,\\quad \\mathcal{I} = \\operatorname{TopK}(s)",
          summary:
            "CSA 通过独立索引分支筛选高价值压缩槽；HCA 以更大步长压缩后直接开放全部历史槽免去索引计算。",
          plainHint:
            overlays.mode === "hca"
              ? "经过大步长分层压缩后，剩下的精华槽已经足够少，模型可以直接全部看一遍，连筛选目录都省了。"
              : "给每个浓缩精华槽配上专属索引标签，快速挑出最相关的 Top-K 个远距槽位交给主注意力读取。",
          supportsPhase: true,
          opIds: ["index-key", "index-score", "topk", "visible"],
        },
        {
          id: "joint",
          title: "窗口 + 长程槽 + Sink 联合 Softmax",
          subtitle: "将局部精细窗口、压缩长程槽与可学习 Sink 纳入统一归一化",
          formula:
            "a_{ij} = \\frac{\\exp(s_{ij})}{\\exp(b_i) + \\sum_{u \\in W \\cup \\mathcal{I}} \\exp(s_{iu})}",
          summary: "调节 Sink 偏置观察概率质量如何在本地窗口、长程压缩槽和无值 Sink 之间动态再分配。",
          plainHint:
            "把眼前的清晰近距词、远处的浓缩精华槽，以及专门吸收多余注意力的“空槽 Sink”放在一起统一分配权重。",
          supportsPhase: true,
          opIds: ["kv", "attn-score", "sink", "softmax", "reduce"],
        },
        {
          id: "inverse",
          title: "逆旋转 (Inverse RoPE) 与输出投影",
          subtitle: "对合并 KV 中的旋转维施加逆旋转 R_t^{-1} 还原内容坐标",
          formula: "O = R_t^{-1}(A V),\\quad y = W_O O",
          summary: "当键与值共享带旋转的槽表示时，注意力加权后需仅对旋转维度施加反向旋转，非旋转维保持不变。",
          plainHint:
            "因为共享缓存里带着位置旋转，融合完内容后需要把旋转角度反向转回去，才能恢复成干净的语义表示。",
          supportsPhase: false,
          opIds: ["inverse", "wo-a", "out"],
        },
      ]

    case "swa":
      return [
        {
          id: "window",
          title: "因果滑动窗口与有效视野",
          subtitle: "每个查询仅关注最近 W 个因果可见位置",
          formula: "W_t = [\\max(0, t - W + 1),\\; t]",
          summary: "无论上下文增长到多长，单层只保留和读取长度不超过 W 的最近历史，打破 O(N) 显存瓶颈。",
          plainHint:
            "只回头看最近 W 个词，更早的历史直接忽略——不管对话写到几万字，每一步要看的内容始终是固定长度。",
          supportsPhase: true,
          opIds: ["window", "kv", "kvproj", "kvnorm", "kv-rope"],
        },
        {
          id: "ring",
          title: "定长 Ring Buffer 循环覆写",
          subtitle: "物理槽位按 t mod W 循环复用，旧 Token t - W 被原地替换",
          formula: "\\mathrm{slot}(t) = t \\bmod W,\\quad \\mathrm{evict}(t) = t - W",
          summary: "拖动当前位置跨越窗口边界 W，直观看清环形缓冲区如何在 O(W) 定长空间内滚动淘汰最旧历史。",
          plainHint:
            "用一个首尾相连的定长环形格子存最近 W 个词，每来一个新词就原地覆盖掉最老的那个，显存永远不会涨。",
          supportsPhase: false,
          opIds: ["cache", "context"],
        },
        {
          id: "sink",
          title: "Window + Attention Sink 联合归一化",
          subtitle: "当窗口内无强相关词元时由可学习 Sink 吸收多余概率质量",
          formula: "p_j = \\frac{\\exp(s_j)}{\\exp(b) + \\sum_{u \\in W_t} \\exp(s_u)}",
          summary:
            "Sink 参与 Softmax 分母归一化但不贡献 Value，避免窗口滑出起始 Token 后注意力被迫过度集中于噪声词。",
          plainHint:
            "当眼前窗口里没有特别相关的词时，让可学习的“注意力水槽（Sink）”把多余权重吸走，防止模型乱盯无关词。",
          supportsPhase: true,
          opIds: ["attn-score", "sink", "softmax", "reduce", "inverse", "wo-a", "out"],
        },
      ]

    case "csa2":
      return [
        {
          id: "owner",
          title: "源层长程 KV 与块级候选池",
          subtitle: "源层执行全量长程打分、自身 Top-K 并按块最大值发布候选池",
          formula:
            "m_b = \\max_{j \\in B_b} s_j^{(\\mathrm{owner})},\\quad P = \\bigcup_{b \\in \\operatorname{TopB}(m)} B_b",
          summary:
            "源层不仅产出可供后续层复用的长程 KV，还将高分块打包为候选池，使未被源层选中的块内邻居得以保留。",
          plainHint:
            "由“源层”负责干最重的活：算好长程压缩内容并给全历史打分，顺手把高分块打包成候选池共享给后面的层。",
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
          title: "重筛层在候选池内重算 Top-K",
          subtitle: "仅对候选池内少量位置重算索引分数，挖掘本层专属高相关位置",
          formula: "\\mathcal{I}^{(\\mathrm{re})} = \\operatorname{TopK}_{j \\in P}(s_j^{(\\mathrm{re})})",
          summary:
            "无需重扫全历史，重筛层只对候选池内位置重新打分，即可选中源层 Top-K 未包含但对本层至关重要的邻居位置。",
          plainHint:
            "“重筛层”不必重扫整篇文章，只在候选池里重新打分挑 Top-K，就能捞回源层漏掉但对本层很关键的邻居词。",
          supportsPhase: false,
          opIds: ["candidates", "topk"],
        },
        {
          id: "reuse",
          title: "复用层共享 KV / 索引与独立主 Q",
          subtitle: "零索引开销继承上游位置集合，但用独立主 Q 计算全新注意力权重",
          formula:
            "\\mathcal{I}^{(\\mathrm{reuse})} = \\mathcal{I}^{(\\mathrm{re})},\\quad A^{(\\mathrm{reuse})} = \\operatorname{softmax}(Q^{(\\mathrm{reuse})} K_{\\mathcal{I}}^\\top)",
          summary:
            "对比重筛层与复用层：两者读取完全相同的稀疏索引与共享长程 KV，但因主 Q 权重独立而产生截然不同的权重分布。",
          plainHint:
            "“复用层”连重筛都省了，直接沿用上游挑好的位置和缓存，只用自己的提问向量 Q 算出全新的注意力分配。",
          supportsPhase: false,
          opIds: ["visible", "latent", "qnorm", "qproj", "q"],
        },
        {
          id: "joint",
          title: "窗口 + 稀疏长程 + Sink 联合注意力",
          subtitle: "本层私有滑动窗口与共享长程稀疏槽经单次联合 Softmax 融合",
          formula:
            "a_{ij} = \\frac{\\exp(s_{ij})}{\\exp(b_i) + \\sum_{u \\in W \\cup \\mathcal{I}} \\exp(s_{iu})}",
          summary:
            "每层保留各自独立的本地滑动窗口 KV，与共享长程稀疏 KV 及 Attention Sink 在同一次 Softmax 中联合竞争。",
          plainHint:
            "每一层仍然保留自己独享的清晰近距滑窗，再和大家共享的远距稀疏内容以及 Sink 放在一起联合打分。",
          supportsPhase: true,
          opIds: ["kv", "attn-score", "sink", "softmax", "reduce"],
        },
        {
          id: "inverse",
          title: "逆旋转与分组低秩输出投影",
          subtitle: "对共享 KV 输出执行逆旋转并经分组 W_{o,a} / W_{o,b} 投影回主干",
          formula:
            "O = R_t^{-1}(A V),\\quad u_g = W_{o,a}^{(g)}\\operatorname{vec}(O_g),\\quad y = W_{o,b}[u_1;\\ldots;u_G]",
          summary: "在输出端先对旋转维施加逆旋转还原语义空间，再通过分组低秩输出矩阵高效映射回隐藏维度。",
          plainHint: "最后把旋转维度反向转回原始坐标系，再通过分组低秩矩阵把多头结果高效投影回模型主干。",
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
