import { dimension, label, type Model, type Layer, type Phase } from "./model.ts"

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
  line: string
}
export const isRead = (s: Step) => s.id === "read" || s.id === "mix"
export const isFFN = (s: Step) => ["mix", "ffn", "write"].includes(s.id)
export const descriptions = {
  CSA2: "压缩稀疏注意力",
  CSA: "压缩稀疏注意力",
  HCA: "高压缩注意力",
  SWA: "滑动窗口注意力",
  DSA: "稀疏注意力",
  GDN: "门控 Delta 网络",
  GQA: "分组查询注意力",
}
export function paths(m: Model, l: Layer): string[] {
  const k = "Top-K · " + m.budget
  switch (l.attention) {
    case "GDN":
      return ["局部卷积", "递归状态"]
    case "GQA":
      return ["因果注意力", "KV 分组"]
    case "DSA":
      return ["MLA 潜变量", k]
    case "SWA":
      return [`SWA · ${m.window}`]
    default:
      return [`SWA · ${m.window}`, l.attention === "HCA" ? "全部可见槽" : k]
  }
}

function attention(m: Model, l: Layer, phase: Phase): Step {
  const a = l.attention,
    q = `${m.heads} × ${m.width}`
  const rows: Rows = [
    ["Q", q],
    ["KV", `${m.kvHeads} × ${m.width}`],
  ]
  let formula = "y = Attention(Q, K, V)",
    body = "",
    line = "724-L789"
  const prefill = l.draft && phase === "prefill"
  switch (a) {
    case "GDN": {
      const x = m.linear!
      rows.splice(
        0,
        2,
        ["Q / K", `${x.keys} × ${x.kWidth}`],
        ["V", `${x.values} × ${x.vWidth}`],
        ["Conv1d 核", String(x.kernel)],
        ["每头状态", `${x.kWidth} × ${x.vWidth}`],
        ["输出门", String(x.values * x.vWidth)],
      )
      body =
        "因果卷积提取局部信息，门控 Delta 规则更新每个头的递归状态。这一层没有按历史长度增长的完整 KV 表。"
      formula = "y = Gate(Norm(q · state))"
      break
    }
    case "GQA":
      rows.push(["Q / KV 组", String(m.heads / m.kvHeads)])
      if (m.linear) rows.push(["输出门", q])
      body = `每 ${m.heads / m.kvHeads} 个查询头共享一个 KV 头，读取当前位置及之前的所有 Token。${m.linear ? "注意力结果经过输出门控。" : ""}`
      if (m.linear) formula = "y = σ(gate) · Attention(Q,K,V)"
      break
    case "DSA":
      rows.splice(
        1,
        1,
        ["KV latent", String(m.kvRank)],
        ["RoPE", String(m.rope)],
        ["V", `${m.heads} × ${m.vHead}`],
      )
      body =
        "Indexer 在原始位置上选取稀疏集合，主注意力使用 MLA 潜变量和位置分量。索引器分数与注意力分数分别计算。"
      formula = "ids = TopK(Indexer(q, k))"
      line = "498-L609"
      break
    case "HCA":
      body = `本地窗口与每 ${l.ratio} 个位置汇总的历史槽共同参与注意力。所有已完成的槽都可见，无需索引器。`
      formula = "KV = [window ; all slots]"
      break
    case "CSA":
      body = "压缩器以 4 为步长，使用重叠分组。Indexer 选择压缩位置，与本地窗口合并读取。"
      formula = "KV = [window ; selected slots]"
      break
    case "CSA2":
      body =
        (l.kv === l.index
          ? l.ratio === 1
            ? "本层按原位置生成槽，省去分组池化，并发布索引键与候选块。"
            : "本层生成压缩 KV 和索引，后续层可直接复用。"
          : l.selection === l.index
            ? `使用 L${l.kv} 的 KV 和候选块，重新计算 Top-K。`
            : `读取 L${l.kv} 的 KV 和 L${l.selection} 选好的 Top-K。`) + "本地窗口和历史槽共同参与注意力。"
      formula = "KV = [window ; selected slots]"
      break
    case "SWA":
      body = l.draft
        ? prefill
          ? "写入主干上下文的窗口 KV，跳过草稿查询与采样。"
          : "每个草稿查询都可读取主干窗口以及整个草稿块。"
        : "每个查询只读本层的因果滑动窗口，没有压缩或索引分支。"
      if (l.draft) line = "1023-L1076"
      formula = prefill ? "cache ← KV(main_x)" : "y = SWA(Q, KV)"
  }
  if (m.id === "dsv4") line = "436-L544"
  if (prefill) rows.shift()
  if (m.window) rows.push(["窗口大小", String(m.window)], ["RoPE", String(m.rope)])
  if (m.qRank && !prefill) rows.unshift(["Q latent", String(m.qRank)])
  if (l.ratio) rows.push(["位置步长", String(l.ratio)])
  if (l.selection !== null || a === "DSA")
    rows.push(["索引头", `${m.indexHeads} × ${m.indexWidth}`], ["Top-K", "≤ " + m.budget])
  if (!prefill) rows.push(["输出", String(m.dim)])
  return {
    id: "attn",
    part: "csa",
    name: a,
    sub: prefill
      ? "写入 KV"
      : a === "GDN"
        ? "Conv + Delta"
        : paths(m, l)
            .map((p) => p.split(" · ")[0])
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
  const delayed = m.id === "dsv41",
    block = ffn ? "FFN" : l.attention
  const prev = l.index > 0 ? label({ ...l, index: l.index - 1 }) + " FFN" : "初始系数"
  const src = delayed ? (ffn ? "本层 Attention" : prev) : "当前子层"
  const name = multi ? "mHC · " + (read ? "读出" : "写回") : read ? "RMSNorm" : "残差相加"
  const shape = dimension(m)
  const rows: Rows = [["残差输入", shape]]
  if (multi) rows.push(["系数投影", `${m.dim * m.streams} → 24`], ["pre / post", "4"], ["comb", "4 × 4"])
  rows.push(["子层宽度", String(m.dim)], ["输出", read ? String(m.dim) : shape])
  const next = ffn
    ? l.index === (l.draft ? m.draft : m.layers).length - 1
      ? "最终读出"
      : "下一层 Attention"
    : "本层 FFN"
  const body = multi
    ? read
      ? `使用${src}提供的 pre 合并四条残差流，经 RMSNorm 送入 ${block}。`
      : `用 post 分配 ${block} 输出，与 comb 混合后的残差相加。${delayed ? "当前 pre 交给" + next + "。" : ""}`
    : read
      ? `对输入做均方根归一化，再进入 ${block}。旁路保留原始输入。`
      : `将 ${block} 输出逐元素加回输入。`
  return {
    id,
    part: "mhc",
    name,
    sub: src,
    body,
    rows,
    formula: multi
      ? read
        ? "h = RMSNorm(Σ preᵢ · xᵢ)"
        : "yⱼ = Σ xᵢ · Cᵢⱼ + postⱼ · z"
      : read
        ? "h = RMSNorm(x)"
        : "y = x + z",
    line: delayed ? "949-L996" : multi ? "673-L705" : "807-L850",
  }
}

function feedForward(m: Model, l: Layer): Step {
  const d = m.dim,
    k = l.intermediate,
    moe = l.experts > 0
  const rows: Rows = [
    ["gate_proj", `${d} → ${k}`],
    ["up_proj", `${d} → ${k}`],
    ["down_proj", `${k} → ${d}`],
  ]
  if (moe) rows.unshift(["router", `${d} → ${l.experts}`], ["专家 ID / 权重", String(l.top)])
  const routing = l.hash
    ? "按 Token ID 查表选专家，使用路由分数计算对应权重。"
    : m.id === "dsv32"
      ? "先进行分组筛选，再从保留组中挑选专家。"
      : m.name.startsWith("Qwen/")
        ? "路由器从全部专家中选取分数最高的一组，归一化后加权汇总。"
        : "修正偏置参与选取。用原始分数归一化并缩放，再加权汇总专家输出。"
  return {
    id: "ffn",
    part: "moe",
    name: moe ? "MoE" : "SwiGLU",
    sub: moe ? `${l.top} routed${l.shared ? " + 1 shared" : ""}` : `${d} → ${k} → ${d}`,
    rows,
    body: moe
      ? routing + (l.shared ? (m.linear ? "另有一个门控共享专家。" : "共享专家始终参与。") : "")
      : "所有 Token 通过同一个前馈网络。两个投影分支逐元素相乘后，降回隐藏维度。",
    formula: moe
      ? "y = Σ wᵢEᵢ(x)" + (l.shared ? (m.linear ? " + σ(g)S(x)" : " + S(x)") : "")
      : "down(SiLU(gate) · up)",
    line: m.id === "dsv4" ? "546-L645" : m.id === "dsv32" ? "646-L805" : "811-L905",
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
        ["main_norm", String(m.dim)],
      ],
      line: "1263-L1285",
      formula: "main = Norm(W · concat(means))",
    })
  if (l.memory && m.memory) {
    const { max, heads, width } = m.memory,
      count = (max - 1) * heads
    steps.push({
      id: "memory",
      part: "engram",
      name: "Engram",
      sub: "N-gram 查表与注入",
      body: "四条残差流分别计算门值，共用一份记忆向量。被掩码屏蔽的位置保持原样。",
      line: "335-L365",
      formula: "x′ⱼ = xⱼ + gateⱼ · V",
      rows: [
        ["hash_ids", String(count)],
        ["lookup", `${count} × ${width}`],
        ["wkv", `${count * width} → ${5 * m.dim}`],
        ["key", dimension(m)],
        ["value", String(m.dim)],
        ["gate", "4"],
        ["output", dimension(m)],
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
      body: "用前一个 Token 的 Markov 向量修正当前 logits 并采样，再结合隐藏态预测置信度。草稿接受数需由主模型验证。",
      line: "1103-L1160",
      formula: "logitsᵢ += bias(tokenᵢ₋₁)",
      rows: [
        ["草稿位置", String(s.block)],
        ["Markov 秩", String(s.rank)],
        ["置信度投影", `${s.rank + m.dim} → 1`],
        ["含种子序列", String(s.block + 1)],
      ],
    })
  return steps
}
