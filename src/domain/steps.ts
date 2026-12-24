import { executionSlots } from "./regions.ts"
import { outputProjection, sharing, draftContext } from "./mechanisms/flash.ts"
import {
  attnRes,
  latentWidth,
  denseName,
  moeName,
  gatedShared,
  expertWidth,
  inLoop,
  dimension,
  label,
  type Model,
  type Layer,
  type Phase,
} from "./model.ts"

import { gatedMLA } from "./mechanisms/hunyuan.ts"
export type Part = "engram" | "mhc" | "csa" | "moe" | "draft"
export type StepId = "memory" | "read" | "attn" | "inject" | "mix" | "ffn" | "write" | "taps" | "head"
export type Rows = [string, string][]
export type Step = {
  id: StepId
  part: Part
  name: string
  sub: string
  body: string
  formula: string
  rows: Rows
  outputProjection?: boolean
  pre?: string
  next?: string
  line: string
}
export const isRead = (s: Step) => s.id === "read" || s.id === "mix"
export const isFFN = (s: Step) => ["mix", "ffn", "write"].includes(s.id)
export function paths(m: Model, l: Layer): string[] {
  if (m.hy4?.flash && l.attention === "DSA") return ["MLA 潜变量", "IndexPool"]
  const k = "Top-K / " + m.budget
  switch (l.attention) {
    case "KDA":
    case "GDN":
      return ["局部卷积", "递归状态"]
    case "GQA":
      return ["因果注意力", "KV 分组"]
    case "MSA":
      return ["块打分", `Top-${m.budget} 块`]
    case "QSA":
      return ["索引压缩", `Top-${m.budget / m.blockSize!} 块`]
    case "MLA":
      return ["KV 潜变量", "因果注意力"]
    case "DSA":
      return ["MLA 潜变量", l.selection !== null && l.index !== l.selection ? `索引 L${l.selection}` : k]
    case "SWA":
      return [`SWA / ${m.window}`]
    default:
      return [`SWA / ${m.window}`, l.attention === "HCA" ? "全部可见槽" : k]
  }
}

function attention(m: Model, l: Layer, phase: Phase): Step {
  if (m.hy4) return gatedMLA(m, l)
  const a = l.attention,
    q = `${m.heads} \\times ${m.width}`
  const rows: Rows = [
    ["Q", q],
    ["KV", `${m.kvHeads} \\times ${m.width}`],
  ]
  let formula = "y = \\operatorname{Attention}(Q,K,V)",
    body = "",
    line = "724-L789"
  const prefill = l.draft && phase === "prefill"
  const plan = sharing(m, l)
  switch (a) {
    case "KDA":
    case "GDN": {
      const x = m.linear!
      rows.splice(
        0,
        2,
        ["Q / K", `${x.keys} \\times ${x.kWidth}`],
        ["V", `${x.values} \\times ${x.vWidth}`],
        ["Conv1d 核", String(x.kernel)],
        ["每头状态", `${x.kWidth} \\times ${x.vWidth}`],
        ["输出门", String(x.values * x.vWidth)],
      )
      body =
        "因果卷积提取局部信息，门控 Delta 规则更新每个头的递归状态。这一层没有按历史长度增长的完整 KV 表。"
      if (a === "KDA") {
        rows.push(
          ["逐通道衰减", `${x.keys} \\times ${x.kWidth}`],
          ["对数衰减下界", String(m.kimi!.gateFloor)],
        )
        body =
          "Q、K、V 先做因果短卷积。每个键通道独立衰减，按头预测更新强度，使用 Delta 规则修正递归状态。读出结果经归一化和输出门控。"
        formula = String.raw`\bar S_t=\mathrm{diag}(\alpha_t)S_{t-1},\quad S_t=\bar S_t+\beta_t k_t(v_t^\top-k_t^\top\bar S_t)`
        break
      }
      formula = "y_t = \\operatorname{Gate}(\\operatorname{Norm}(q_t S_t))"
      break
    }
    case "GQA":
      rows.push(["Q / KV 组", String(m.heads / m.kvHeads)])
      if (m.linear) rows.push(["输出门", q])
      if (m.rope) rows.push(["RoPE 维度", String(m.rope)])
      rows.push([
        "Q / K 归一化",
        m.qkNorm === "none" ? "无" : m.qkNorm === "layer" ? "Q、K 分别跨头归一化" : "逐头",
      ])
      if (m.qkvBias) rows.push(["QKV 偏置", "有"])
      body = `每 ${m.heads / m.kvHeads} 个查询头共享一对 K、V 头，读取当前位置及之前的所有 Token。${m.linear ? "注意力结果经过输出门控。" : ""}`
      if (m.qkNorm === "layer") body += "Q 和 K 分别在拼接后的全部头上做 RMSNorm。"
      if (m.rope) body += `每个头仅旋转 ${m.rope} 维。`
      formula =
        "y_i=" +
        (m.linear ? "\\sigma(g_i)\\odot " : "") +
        "\\operatorname{softmax}\\!\\left(\\frac{Q_i K_j^{\\mathsf T}}{\\sqrt{d_h}}+M\\right)V_j"
      break
    case "QSA":
    case "MSA": {
      const qsa = a === "QSA",
        size = m.blockSize!,
        blocks = qsa ? m.budget / size : m.budget
      rows.push(
        ["RoPE", String(m.rope)],
        ["索引头", `${m.indexHeads} \\times ${m.indexWidth}`],
        ["块大小", String(size)],
        ["块预算", String(blocks)],
      )
      if (qsa) rows.push(["索引 KV 头", String(m.gated!.indexKV)], ["输出门", q])
      body = qsa
        ? `每 ${size} 个位置压缩成一个索引键，在完整块中选择至多 ${blocks} 块，另读当前未完成块的可见位置。注意力结果经逐通道门控。`
        : `每个索引头对 ${size} 个位置的块取最大分数，按 ${blocks} 块预算选择并保留当前局部块。在选中的块内执行因果分组注意力。Q、K 逐头归一化。`
      formula = qsa
        ? "y=\\sigma(g)\\odot\\operatorname{Attn}_{\\mathcal I\\cup T}(Q,K,V)"
        : "s_b=\\max_{t\\in b}\\langle q^I,k^I_t\\rangle"
      break
    }
    case "MLA":
    case "DSA":
      rows.splice(
        1,
        1,
        ["KV latent", String(m.kvRank)],
        [m.kimi ? "共享键（NoPE）" : "RoPE", String(m.kimi?.extraKey ?? m.rope)],
        ["V", `${m.heads} \\times ${m.vHead}`],
      )
      if (m.kimi) {
        if (a === "DSA")
          rows.push(
            ["Indexer K", m.kimi.indexNorm === "layernorm" ? "LayerNorm + bias" : "RMSNorm"],
            ["Indexer RoPE", "无"],
          )
        rows.push(["输出门", `${m.heads} \\times ${m.vHead}`])
        body =
          `共享 ${m.kimi.extraKey} 维键分量，Q、K 均不做旋转。` +
          (a === "DSA"
            ? `索引器的键使用${m.kimi.indexNorm === "layernorm" ? "带偏置的 LayerNorm" : " RMSNorm"}，索引 Q、K 不做旋转。选择至多 ${m.budget} 个历史位置。`
            : "读取全部可见位置。") +
          "输出经 Sigmoid 门控后投影。"
        formula = "y=W_o(\\sigma(W_g h)\\odot\\operatorname{Attn}(Q,K,V))"
        break
      }
      if (a === "MLA") {
        body = "共享低秩 KV 潜变量和独立的旋转位置分量，读取所有可见位置。"
        formula = "c_t=W_{DKV}h_t,\\quad V_t=W_{UV}c_t"
        break
      }
      body =
        "Indexer 在原始位置上选取稀疏集合，主注意力使用 MLA 潜变量和位置分量。索引器分数与注意力分数分别计算。"
      formula = "\\mathcal I = \\operatorname{TopK}(\\operatorname{Indexer}(q,k))"
      if (l.selection !== null && l.selection !== l.index) {
        body = `复用 L${l.selection} 的 Top-K 位置，本层独立计算 Q 和 MLA 的 KV 潜变量。`
        formula = `\\mathcal I_{${l.index}}=\\mathcal I_{${l.selection}}`
      }
      if (inLoop(m, l)) {
        rows.push(["第二轮滑窗", String(m.loop!.window)], ["执行位置", executionSlots(m, l).join(", ")])
        body += ` 第二轮沿用首轮 Top-K 位置，用新查询对首轮稀疏 KV 和本轮最近 ${m.loop!.window} 个位置的 KV 联合打分，只做一次 Softmax。`
        formula = "y_2=\\operatorname{Attn}(Q_2,[K_1[\\mathcal I];K_{2,W}],[V_1[\\mathcal I];V_{2,W}])"
      }
      line = "498-L609"
      break
    case "HCA":
      body = `本地窗口与每 ${l.ratio} 个位置汇总的历史槽共同参与注意力。所有已完成的槽都可见，无需索引器。`
      formula = "\\mathrm{KV} = [\\mathrm{KV}_{\\mathrm{win}},\\mathrm{KV}_{\\mathrm{all}}]"
      break
    case "CSA":
      body = "压缩器以 4 为步长，使用重叠分组。Indexer 选择压缩位置，与本地窗口合并读取。"
      formula = "\\mathrm{KV} = [\\mathrm{KV}_{\\mathrm{win}},\\mathrm{KV}_{\\mathcal I}]"
      break
    case "CSA2":
      body =
        (plan.producer
          ? plan.publishes
            ? "本层计算 1:1 长程 KV 和 Top-K，同时生成候选池，供后续层重算 Top-K。"
            : "本层计算压缩后的长程 KV 和 Top-K，供后续层复用。"
          : plan.reselect
            ? `复用 L${plan.kv} 的长程 KV，在 L${plan.candidate} 的候选池内重算 Top-K。`
            : `复用 L${plan.kv} 的长程 KV 和 L${plan.index} 的 Top-K。`) + "本地窗口和历史槽共同参与注意力。"
      formula = "\\mathrm{KV} = [\\mathrm{KV}_{\\mathrm{win}},\\mathrm{KV}_{\\mathcal I}]"
      break
    case "SWA":
      body = l.draft
        ? prefill
          ? "写入主干上下文的窗口 KV，跳过草稿查询与采样。"
          : "三个阶段各自读取主干上下文缓存，并拼接本阶段的草稿 KV。每个查询可见整个草稿块。"
        : "每个查询只读本层的因果滑动窗口，没有压缩或索引分支。"
      if (l.draft) line = "1023-L1076"
      formula = prefill
        ? "\\mathrm{cache}\\gets \\mathrm{KV}(x_{\\mathrm{main}})"
        : "y=\\operatorname{SWA}(Q,\\mathrm{KV})"
  }
  if (m.modelType === "deepseek_v4") line = "436-L544"
  if (prefill) rows.shift()
  if (m.window) rows.push(["窗口大小", String(m.window)], ["RoPE", String(m.rope)])
  if (m.qRank && a !== "KDA" && !prefill) rows.unshift(["Q latent", String(m.qRank)])
  if (l.ratio) rows.push(["位置步长", String(l.ratio)])
  if (l.selection !== null || a === "DSA")
    rows.push(
      [plan.reuseTopK ? `索引头 · L${plan.index}` : "索引头", `${m.indexHeads} \\times ${m.indexWidth}`],
      ["Top-K", "\\leq " + m.budget],
    )
  if (m.flash && !prefill) {
    const o = outputProjection(m)
    rows.push(
      ["Attention sink", String(m.heads)],
      ["逆旋转维度", String(m.rope)],
      ["Wo A（" + o.groups + " 组）", o.width + " \\to " + o.rank],
      ["Wo B", o.joined + " \\to " + m.dim],
    )
    if (plan.localIndex) rows.push(["索引头权重投影", m.dim + " \\to " + m.indexHeads])
    if (l.draft) rows.push(["草稿块", String(draftContext(m, l).block)])
  }
  if (!prefill) rows.push(["输出", String(m.dim)])
  return {
    id: "attn",
    outputProjection: !!m.flash && !prefill,
    part: "csa",
    name: a,
    sub: prefill
      ? "写入 KV"
      : a === "GDN" || a === "KDA"
        ? "Conv + Delta"
        : paths(m, l)
            .map((p) => p.split(" / ")[0])
            .join(" + "),
    rows,
    body,
    formula,
    line,
  }
}

function residual(m: Model, l: Layer, id: "read" | "inject" | "mix" | "write"): Step {
  const read = id === "read" || id === "mix",
    ffn = id === "mix" || id === "write",
    multi = m.streams > 1
  const delayed = !!m.flash,
    block = ffn ? "FFN" : l.attention
  const prev = l.index > 0 ? label({ ...l, index: l.index - 1 }) + " FFN" : "初始系数"
  const src = delayed ? (ffn ? "本层 Attention" : prev) : "当前子层"
  const name = multi ? "mHC / " + (read ? "读出" : "写回") : read ? "RMSNorm" : "残差相加"
  const shape = dimension(m)
  const rows: Rows = [["残差输入", shape]]
  if (m.hy4)
    return {
      id,
      part: "mhc",
      name: "iHC / " + (read ? "读出" : "写回"),
      sub: block,
      line: "",
      rows: [
        ...rows,
        ["系数投影", `${m.streams * m.dim} \\to ${2 * m.streams}`],
        ["门控偏移量", String(m.hy4.eps)],
        ["输出", read ? String(m.dim) : shape],
      ],
      body: read
        ? "展平各路残差，按均方根缩放投影结果。两组系数分别经缩放、偏置和 Sigmoid 得到本子层的读出门和写回门。加权读出后做 RMSNorm。"
        : "各路残差保持恒等连接。写回门使用本子层读出时生成的系数，按流缩放子层输出后分别相加。",
      formula: read
        ? "h=\\operatorname{RMSNorm}(\\sum_i p_i x_i),\\quad p_i=\\sigma(a_i)+\\varepsilon"
        : "y_j=x_j+q_j z,\\quad q_j=2\\sigma(b_j)+\\varepsilon",
    }
  if (m.kimi) {
    const { boundary, blocks } = attnRes(m, l, ffn)
    return {
      id,
      part: "mhc",
      name: read ? (blocks ? "AttnRes" : "RMSNorm") : boundary ? "新块起点" : "块内累加",
      sub: block,
      line: "",
      rows: [
        ["块大小", String(m.kimi.block)],
        ["已存块", String(blocks)],
        ["输出", shape],
      ],
      body: read
        ? blocks
          ? (boundary ? "先读取上一块的完整前缀，写回时再存档。" : "当前前缀与已存块一起参与深度注意力。") +
            "对归一化向量打分，跨块 Softmax 后加权汇总原向量，再做 RMSNorm。"
          : "首层直接归一化输入，原始嵌入作为第一个已存块。"
        : boundary
          ? l.index
            ? "保存上一块的完整前缀，Attention 输出初始化新块。"
            : "保存原始嵌入，Attention 输出初始化首块。"
          : "把子层输出累加到当前块前缀，供下一个子层读取。",
      formula: read
        ? blocks
          ? "p=\\operatorname{softmax}(\\operatorname{RMSNorm}(B)w),\\quad h=\\operatorname{RMSNorm}(B^\\top p)"
          : "h=\\operatorname{RMSNorm}(x)"
        : boundary
          ? "x'=z"
          : "x'=x+z",
    }
  }
  if (m.gated)
    return {
      id,
      part: "mhc",
      name: "Gated residual / " + (read ? "读出" : "写回"),
      sub: block,
      line: "",
      rows: [
        ["残差流", shape],
        ["门控秩", String(m.gated.rank)],
        ["输出", read ? String(m.dim) : shape],
      ],
      body: read
        ? "各路独立归一化，拼接后通过低秩投影生成逐通道门值，门控后的四路向量取平均。"
        : "从归一化输入计算各路注入权重，子层输出缩放后加回各自的原始残差。",
      formula: read ? "h=\\tfrac14\\sum_i g_i\\odot\\hat x_i" : "y_i=x_i+2\\sigma((W\\hat x)_i/4)z",
    }
  if (multi)
    rows.push(
      ["系数投影", `${m.dim * m.streams} \\to 24`],
      ["读出与写回系数", "4"],
      ["残差混合矩阵", "4 \\times 4"],
    )
  rows.push(["子层宽度", String(m.dim)], ["输出", read ? String(m.dim) : shape])
  const next = ffn
    ? l.index === (l.draft ? m.draft : m.layers).length - 1
      ? "最终读出"
      : "下一层 Attention"
    : "本层 FFN"
  const body = multi
    ? read
      ? `使用${src}提供的 pre 合并四条残差流，经 RMSNorm 送入 ${block}。`
      : `用当前子层的 post 分配 ${block} 输出，与 comb 混合后的残差相加。${delayed ? "当前 pre 交给" + next + "。" : ""}`
    : read
      ? `对输入做均方根归一化，再进入 ${block}。旁路保留原始输入。`
      : `将 ${block} 输出逐元素加回输入。`
  return {
    id,
    part: "mhc",
    name,
    pre: src,
    next: delayed ? next + " pre" : undefined,
    sub: read ? src : block + " 输出",
    body,
    rows,
    formula:
      read && m.swigluOai
        ? "h=(1+\\gamma)\\odot x/\\mathrm{rms}(x)"
        : multi
          ? read
            ? "h=\\operatorname{RMSNorm}\\left(\\sum_{i=0}^{3} p_i x_i\\right)"
            : "y_j=\\sum_{i=0}^{3} C_{ij}x_i + q_j z"
          : read
            ? "h=\\gamma\\odot\\frac{x}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^d x_i^2+\\varepsilon}}"
            : "y = x + z",
    line: delayed ? "949-L996" : multi ? "673-L705" : "807-L850",
  }
}

function feedForward(m: Model, l: Layer): Step {
  const d = expertWidth(m, l),
    k = l.intermediate,
    moe = l.experts > 0
  const rows: Rows = [
    ["Gate 投影", `${d} \\to ${k}`],
    ["Up 投影", `${d} \\to ${k}`],
    ["Down 投影", `${k} \\to ${d}`],
  ]
  if (m.swigluOai)
    rows.push(["SwiGLU-OAI 系数", String(m.swigluOai.alpha)], ["限幅", String(m.swigluOai.limit)])
  if (m.flash) rows.push(["路由评分", "Sqrt-Softplus"], ["SwiGLU 限幅", String(m.flash.limit)])
  if (m.hy4 && moe) rows.push(["路由专家限幅", String(m.hy4.limit)])
  if (latentWidth(m) && moe)
    rows.push(["路由分支", `${m.dim} \\to ${d} \\to ${m.dim}`], ["共享专家", `${l.shared} \\times ${m.dim}`])
  if (moe) rows.unshift(["路由投影", `${m.dim} \\to ${l.experts}`], ["专家 ID / 权重", String(l.top)])
  const routing = l.hash
    ? "按 Token ID 查表选专家，使用路由分数计算对应权重。"
    : m.id === "dsv32"
      ? "先进行分组筛选，再从保留组中挑选专家。"
      : m.router === "sigmoid"
        ? "Sigmoid 打分后加修正偏置选取专家，使用未加偏置的入选分数归一化。"
        : m.router === "softmax"
          ? `路由器选出得分最高的 ${l.top} 个专家，归一化权重后汇总输出。`
          : "修正偏置参与选取。用原始分数归一化并缩放，再加权汇总专家输出。"
  return {
    id: "ffn",
    part: "moe",
    name: moe ? moeName(m) : denseName(m),
    sub: moe ? `${l.top} routed${l.shared ? " + " + l.shared + " shared" : ""}` : `${d} \\to ${k} \\to ${d}`,
    rows,
    body:
      (m.hy4 && moe ? `仅路由专家限幅，Gate 上限和 Up 对称限幅均为 ${m.hy4.limit}。` : "") +
      (m.hy4?.flash
        ? (moe
            ? `路由使用 ${m.dim} 维输入。选中专家在 ${d} 维空间计算，汇总升维后与全宽共享分支相加。`
            : "") + "输出再经 RMSNorm。"
        : "") +
      (inLoop(m, l) ? "两轮共用专家权重，路由分别计算。" : "") +
      (m.kimi
        ? `SiTU-GLU 对 Gate 和 Up 分别以 ${m.kimi.beta}、${m.kimi.upBeta} 为尺度做双曲正切限幅。` +
          (moe
            ? `路由专家在 ${d} 维潜空间计算，加权后归一化并升维，与 ${l.shared} 个全宽共享专家的输出相加。`
            : "")
        : "") +
      (m.swigluOai ? "SwiGLU-OAI 对 Gate 作上限裁剪，对 Up 作对称裁剪后加一。" : "") +
      (moe
        ? (m.flash ? `路由使用 Sqrt-Softplus 评分。Gate 上限为 ${m.flash.limit}，Up 对称限幅。` : "") +
          routing +
          (l.shared ? (gatedShared(m) ? "另有一个门控共享专家。" : "共享专家始终参与。") : "")
        : m.kimi
          ? ""
          : "所有 Token 通过同一个前馈网络。Gate 分支经 SiLU 激活后与 Up 分支逐元素相乘，降回隐藏维度。"),
    formula: m.hy4?.flash
      ? moe
        ? "y=\\operatorname{RMSNorm}(P_u\\sum_i w_i E_i(P_d x)+S(x))"
        : "y=\\operatorname{RMSNorm}(\\operatorname{SwiGLU}(x))"
      : m.kimi
        ? moe
          ? "y=P_u\\operatorname{RMSNorm}(\\sum_i w_i E_i(P_d x))+S(x)"
          : `a=${m.kimi.beta}\\tanh(g/${m.kimi.beta})\\sigma(g),\\quad y=W_d(a\\odot ${m.kimi.upBeta}\\tanh(u/${m.kimi.upBeta}))`
        : moe
          ? "y=\\sum_{i\\in\\mathcal{I}}w_i E_i(x)" +
            (l.shared ? (gatedShared(m) ? "+\\sigma(g)S(x)" : " + S(x)") : "")
          : m.swigluOai
            ? `y=W_d(\\bar g\\sigma(${m.swigluOai.alpha}\\bar g)\\odot(1+\\bar u))`
            : "y=W_d(\\operatorname{SiLU}(W_g x)\\odot W_u x)",
    line: m.modelType === "deepseek_v4" ? "546-L645" : m.id === "dsv32" ? "646-L805" : "811-L905",
  }
}

export function stepsFor(m: Model, l: Layer, phase: Phase) {
  const steps: Step[] = []
  const s = m.spark
  if (l.draft && s && l.index === 0)
    steps.push({
      id: "taps",
      part: "draft",
      name: "DSpark",
      sub: "主干输入抽取",
      body: "在三个目标层进入 Block 前分别沿残差流求均值，再按隐藏维拼接。投影和归一化后送到各草稿阶段。",
      rows: [
        ["抽取", s.targets.join(" / ")],
        ["输入", dimension(m)],
        ["拼接", String(m.dim * s.targets.length)],
        ["主干归一化", String(m.dim)],
      ],
      line: "1263-L1285",
      formula: "x_{\\mathrm{main}} = \\operatorname{Norm}(W[\\bar{x}_1,\\bar{x}_2,\\bar{x}_3])",
    })
  if (l.ple && m.gated) {
    const g = m.gated
    steps.push({
      id: "memory",
      part: "engram",
      name: "PLE",
      sub: "N-gram",
      line: "",
      body: "双词和三词组合分别哈希查表，投影后计算键与各路残差的归一化点积，按隐藏宽度的平方根缩放，再经带符号开方和 Sigmoid 得到门值。门控记忆与扩张卷积输出一起注入。",
      formula: "x'_i=x_i+v_i+\\operatorname{SiLU}(\\operatorname{Conv}(\\hat v_i))",
      rows: [
        ["N-gram 基础词表", String(g.vocab)],
        ["每阶哈希头", String(g.heads)],
        ["嵌入宽度", String(g.pleWidth)],
        ["卷积核", String(g.kernel)],
        ["膨胀率", String(g.max)],
      ],
    })
  }
  if (l.memory && m.memory) {
    const { max, heads, width } = m.memory,
      count = (max - 1) * heads
    steps.push({
      id: "memory",
      part: "engram",
      name: "Engram",
      sub: "N-gram 查表与注入",
      body: m.hy4
        ? "二元和三元组分别哈希查表。归一化后投影为逐流键和共享值。每路对缩放点积做带符号开方与 Sigmoid，用门值和逐通道偏移量调制归一化的共享值。无有效哈希时保留原输入。"
        : "四条残差流分别计算门值，共享同一个记忆向量。查询和记忆键的通道权重逐元素相乘。图像等被掩码屏蔽的位置保持原样。",
      line: "335-L365",
      formula: m.hy4 ? "x'_j=x_j+m(g_j+s_j)\\odot\\operatorname{RMSNorm}(V)" : "x'_j=x_j+g_j V",
      rows: [
        ["哈希索引", String(count)],
        ["查表结果", `${count} \\times ${width}`],
        ["键值投影", `${count * width} \\to ${5 * m.dim}`],
        ["记忆键", dimension(m)],
        ["共享值", String(m.dim)],
        ["注入门值", String(m.streams)],
        ["输出", dimension(m)],
      ],
    })
  }
  const attn = attention(m, l, phase)
  if (l.draft && phase === "prefill") return [...steps, attn]
  steps.push(
    residual(m, l, "read"),
    attn,
    residual(m, l, "inject"),
    residual(m, l, "mix"),
    feedForward(m, l),
    residual(m, l, "write"),
  )
  if (l.draft && s && l.index === m.draft.length - 1)
    steps.push({
      id: "head",
      part: "draft",
      name: "Markov",
      sub: "采样与置信度",
      body: "用前一个 Token 的 Markov 向量修正当前 logits 并采样，再结合隐藏态预测置信度。线性置信分数经 Sigmoid 转成接受概率，实际接受数由主模型验证。",
      line: "1103-L1160",
      formula: "\\ell'_i = \\ell_i + b(t_{i-1})",
      rows: [
        ["并行输入", `1 个种子 + ${s.block - 1} 个噪声`],
        ["草稿位置", String(s.block)],
        ["Markov 秩", String(s.rank)],
        ["置信度投影", `${s.rank + m.dim} \\to 1`],
        ["种子与预测序列", `1 + ${s.block} = ${s.block + 1}`],
      ],
    })
  return steps
}
