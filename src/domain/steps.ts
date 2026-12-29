import { residual } from "./mechanisms/residual.ts"
import { feedForward } from "./mechanisms/ffn.ts"
import { attention } from "./mechanisms/attention.ts"
import { dimension, type Model, type Layer, type Phase } from "./model.ts"

export { paths } from "./mechanisms/attention.ts"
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

export function stepsFor(m: Model, l: Layer, phase: Phase) {
  const steps: Step[] = []
  const s = m.spark
  if (l.draft && s && l.index === 0)
    steps.push({
      id: "taps",
      part: "draft",
      name: "DSpark",
      sub: "主干隐状态抽取",
      body: "在三个目标层进入 Block 前分别沿残差流求均值，再按隐藏维度拼接。投影和归一化后送到各 Draft 阶段。",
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
      body: "2-gram 和 3-gram 分别哈希查表，投影后计算 Key 与各路残差的归一化点积，按隐藏维度的平方根缩放，再经符号保留开方和 Sigmoid 得到门控值。门控记忆与空洞卷积输出一起注入。",
      formula: "x'_i=x_i+v_i+\\operatorname{SiLU}(\\operatorname{Conv}(\\hat v_i))",
      rows: [
        ["N-gram 基础词表", String(g.vocab)],
        ["每阶哈希头", String(g.heads)],
        ["嵌入维度", String(g.pleWidth)],
        ["卷积核", String(g.kernel)],
        ["Dilation", String(g.max)],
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
        ? "2-gram 和 3-gram 分别哈希查表。归一化后投影为逐流 Key 和共享 Value。每路对缩放点积做符号保留开方与 Sigmoid，用门控值和逐通道偏移量加权归一化的共享 Value。无有效哈希时保留原输入。"
        : "四条残差流分别计算门控值，共享同一个记忆向量。Q 和 Memory Key 的通道权重逐元素相乘。图像等被掩码屏蔽的位置保持原样。",
      line: "335-L365",
      formula: m.hy4 ? "x'_j=x_j+m(g_j+s_j)\\odot\\operatorname{RMSNorm}(V)" : "x'_j=x_j+g_j V",
      rows: [
        ["哈希索引", String(count)],
        ["查表结果", `${count} \\times ${width}`],
        ["KV 投影", `${count * width} \\to ${5 * m.dim}`],
        ["Memory Key", dimension(m)],
        ["共享 Value", String(m.dim)],
        ["注入门控值", String(m.streams)],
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
        ["Draft 位置", String(s.block)],
        ["Markov 秩", String(s.rank)],
        ["置信度投影", `${s.rank + m.dim} \\to 1`],
        ["种子与预测序列", `1 + ${s.block} = ${s.block + 1}`],
      ],
    })
  return steps
}
