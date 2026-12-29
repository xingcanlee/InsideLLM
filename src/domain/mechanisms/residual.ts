import type { Rows, Step } from "../steps.ts"
import { dimension, label, attnRes, residualPlan, usesOffsetNorm, type Model, type Layer } from "../model.ts"

export function residual(m: Model, l: Layer, id: "read" | "inject" | "mix" | "write"): Step {
  const plan = residualPlan(m)
  const read = id === "read" || id === "mix",
    ffn = id === "mix" || id === "write",
    multi = plan.kind === "mHC"
  const delayed = plan.delayed,
    block = ffn ? "FFN" : l.attention
  const prev = l.index > 0 ? label({ ...l, index: l.index - 1 }) + " FFN" : "初始系数"
  const src = delayed ? (ffn ? "本层 Attention" : prev) : "当前子层"
  const name = multi ? "mHC / " + (read ? "读出" : "写回") : read ? "RMSNorm" : "残差相加"
  const shape = dimension(m)
  const rows: Rows = [["残差输入", shape]]
  if (plan.kind === "iHC")
    return {
      id,
      part: "mhc",
      name: "iHC / " + (read ? "读出" : "写回"),
      sub: block,
      line: "",
      rows: [
        ...rows,
        ["系数投影", `${m.streams * m.dim} \\to ${plan.coefficients}`],
        ["门控偏移量", String(plan.eps)],
        ["输出", read ? String(m.dim) : shape],
      ],
      body: read
        ? "展平各路残差，按 RMS 缩放投影结果。两组系数分别经缩放、偏置和 Sigmoid 得到本子层的读出门和写回门。加权读出后做 RMSNorm。"
        : "各路残差保持恒等直连。写回门使用本子层读出时生成的系数，按流缩放子层输出后分别相加。",
      formula: read
        ? "h=\\operatorname{RMSNorm}(\\sum_i p_i x_i),\\quad p_i=\\sigma(a_i)+\\varepsilon"
        : "y_j=x_j+q_j z,\\quad q_j=2\\sigma(b_j)+\\varepsilon",
    }
  if (plan.kind === "AttnRes") {
    const { boundary, blocks } = attnRes(m, l, ffn)
    return {
      id,
      part: "mhc",
      name: read ? (blocks ? "AttnRes" : "RMSNorm") : boundary ? "新块起点" : "块内累加",
      sub: block,
      line: "",
      rows: [
        ["块大小", String(plan.block)],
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
  if (plan.kind === "Gated residual")
    return {
      id,
      part: "mhc",
      name: "Gated residual / " + (read ? "读出" : "写回"),
      sub: block,
      line: "",
      rows: [
        ["残差流", shape],
        ["门控秩", String(plan.rank)],
        ["输出", read ? String(m.dim) : shape],
      ],
      body: read
        ? "各路独立归一化，拼接后通过低秩投影生成逐通道门控值，门控后的四路向量取平均。"
        : "从归一化输入计算各路注入权重，子层输出缩放后加回各自的原始残差。",
      formula: read ? "h=\\tfrac14\\sum_i g_i\\odot\\hat x_i" : "y_i=x_i+2\\sigma((W\\hat x)_i/4)z",
    }
  if (multi)
    rows.push(
      ["系数投影", `${m.dim * m.streams} \\to ${plan.coefficients}`],
      ["读出与写回系数", String(m.streams)],
      ["残差混合矩阵", `${m.streams} \\times ${m.streams}`],
    )
  rows.push(["子层维度", String(m.dim)], ["输出", read ? String(m.dim) : shape])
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
      ? `对输入做 RMSNorm，${usesOffsetNorm(m) ? "用 1 + γ 缩放后" : ""}再进入 ${block}。旁路保留原始输入。`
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
      read && usesOffsetNorm(m)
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
