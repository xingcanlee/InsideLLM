import { attentionSink } from "./terms.ts"
import type { Op, Port } from "../graph.ts"
import type { Part } from "../steps.ts"

export const categories = {
  input: "输入",
  reference: "跨层引用",
  parameter: "可学习参数",
  projection: "线性投影",
  norm: "归一化",
  rotation: "位置编码",
  activation: "激活函数",
  elementwise: "逐元素运算",
  dot: "内积",
  concat: "拼接",
  reshape: "张量变换",
  weighted: "加权归约",
  mean: "均值归约",
  router: "路由评分",
  select: "选择",
  dispatch: "专家分发",
  lookup: "查表",
  cache: "缓存",
  coefficient: "混合系数",
  convolution: "卷积",
  recurrent: "循环更新",
  hash: "哈希",
  expert: "专家计算",
  attention: "注意力评分",
  index: "索引评分",
  sampling: "采样",
  mix: "残差混合",
  compression: "压缩",
  gating: "门控",
  positions: "位置筛选",
} as const
export type OperatorKind = keyof typeof categories
const kinds: Record<string, OperatorKind> = {
  "ihc-pre": "coefficient",
  "ihc-post": "input",
  "post-norm": "norm",
  pool: "compression",
  expand: "positions",
  window: "positions",
  offset: "elementwise",
  "stored-blocks": "input",
  bank: "concat",
  depth: "dot",
  attnres: "weighted",
  store: "cache",
  start: "reshape",
  "latent-in": "projection",
  "latent-out": "projection",
  "latent-norm": "norm",
  "q-nope": "projection",
  "pass-input": "input",
  "pass-window": "cache",
  saved: "cache",
  "pass-q": "projection",
  banks: "concat",
  "pass-score": "attention",
  joint: "activation",
  "pass-values": "weighted",
  "pass-out": "projection",
  state: "input",
  x: "input",
  block: "input",
  prev: "input",
  mask: "input",
  token: "input",
  sink: "parameter",
  channel: "parameter",
  kvproj: "projection",
  qproj: "projection",
  wk: "projection",
  "index-weights": "projection",
  "wo-a": "projection",
  out: "projection",
  confidence: "projection",
  bias: "projection",
  logits: "projection",
  proj: "projection",
  "hc-down": "projection",
  "hc-up": "projection",
  "ple-key": "projection",
  "ple-value": "projection",
  Qproj: "projection",
  Kproj: "projection",
  latent: "projection",
  v: "projection",
  up: "projection",
  down: "projection",
  z: "projection",
  coeff: "projection",
  "branch-norm": "norm",
  "ple-norm": "norm",
  qnorm: "norm",
  kvnorm: "norm",
  Qnorm: "norm",
  Knorm: "norm",
  comb: "norm",
  softmax: "norm",
  weights: "norm",
  "kv-rope": "rotation",
  q: "rotation",
  inverse: "rotation",
  accept: "activation",
  activation: "activation",
  sqrt: "activation",
  context: "cache",
  cache: "cache",
  pre: "coefficient",
  weight: "coefficient",
  next: "coefficient",
  sum: "elementwise",
  mul: "elementwise",
  post: "elementwise",
  update: "elementwise",
  "gated-value": "elementwise",
  dot: "dot",
  cat: "concat",
  concat: "concat",
  flat: "reshape",
  key: "reshape",
  value: "reshape",
  reduce: "weighted",
  aggregate: "weighted",
  collapse: "weighted",
  mix: "mix",
  router: "router",
  top: "select",
  topk: "select",
  table: "lookup",
  markov: "lookup",
  dispatch: "dispatch",
  shared: "expert",
  hash: "hash",
  sample: "sampling",
  compress: "compression",
  "attn-score": "attention",
  "index-score": "index",
  "index-q": "projection",
  "index-key": "projection",
  "index-norm": "norm",
  blocks: "positions",
  visible: "positions",
  gates: "gating",
  "output-gate": "gating",
  conv: "convolution",
  "ple-conv": "convolution",
  delta: "recurrent",
}

// IDs are local to a subgraph. Never infer semantics from display text.
export function classify(part: Part, id: string, inputs: Op["inputs"], source?: number): OperatorKind {
  if (source !== undefined) return "reference"
  if (id.startsWith("mean")) return "mean"
  if (id === "norm") return Object.keys(inputs).length ? "norm" : "input"
  if (id === "gate") return part === "moe" || (part === "csa" && !inputs.delta) ? "projection" : "gating"
  if (id === "visible" && inputs.context) return "concat"
  if (id === "main") return inputs.x ? "norm" : "input"
  if (id === "kv")
    return part === "engram" ? "projection" : inputs.k ? "rotation" : inputs.x ? "cache" : "projection"
  const kind = kinds[id]
  if (!kind) throw new Error("Missing operator kind for " + part + "." + id)
  return kind
}
export type RepeatGroup = { label: string; count: number; members: string[]; output: string }
export function logicalShape(op: Op) {
  const group = op.repeat
  return group?.output === op.id ? `${group.count} \\times ${op.outputs.out}` : op.outputs.out
}
const roles: Record<string, string> = {
  indices: "所选索引",
  weights: "权重",
  expert: "路由专家输出",
  scores: "路由分数",
  shared: "共享分支",
  routed: "路由分支",
  residual: "残差",
  update: "更新量",
  q: "Q",
  k: "K",
  v: "V",
  kv: "KV",
  cache: "共享 KV 缓存",
  context: "上下文缓存",
  gate: "门控值",
  channel: "通道权重",
  pre: "读出系数",
  comb: "混合矩阵",
  indexQ: "索引 Q",
  key: "索引 Key",
  prob: "注意力权重",
  candidates: "候选块",
  sink: attentionSink,
}
export function inputRole(op: Op, key: string, port: Port) {
  if (Object.keys(op.inputs).length < 2) return
  if (key === "h") return op.id === "dot" || op.id === "update" ? "残差输入" : "隐藏状态"
  if (key === "indices" && (op.id === "dispatch" || op.id === "weights")) return "专家索引"
  if (op.id === "aggregate" && key === "weights") return "路由权重"
  if (op.id === "dot" && key === "key") return "Memory Key"
  if (op.id === "mul") return key === "a" ? "门控分支" : "上投影分支"
  if (op.id === "visible" && key === "kv") return op.inputs.context ? "Draft 块" : "局部滑窗"
  if (key === "scores" && op.id === "softmax") return "注意力分数"
  if (port.node.startsWith("mean")) return "层输入残差均值"
  return roles[key]
}

const axes: Record<string, string> = {
  N: "历史 Token 或压缩条目数",
  H: "Q 头数",
  W: "滑窗内有效 Token 数",
  K: "可见 Key 数",
  B: "候选块数",
  k: "每个索引头选中的块数",
}

export function shapeSymbols(shape: string) {
  return [...new Set(shape.match(/\b[HKNWBk]\b/g))]
    .map((key) => `${key} 为${/^[A-Za-z]/.test(axes[key]) ? " " : ""}${axes[key]}`)
    .join("，")
}
