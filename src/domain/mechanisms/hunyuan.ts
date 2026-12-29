import { flashMath } from "./flash.ts"
import { attentionSink, sinkDescription } from "./terms.ts"
import { attentionHeads, dimension, type IndexPool, type Model, type Layer } from "../model.ts"
import type { Step, Rows } from "../steps.ts"
import type { Add, Port } from "../graph.ts"

export function poolBudget(pool: IndexPool, position: number) {
  const history = Math.min(pool.groups - 1, Math.floor(position / pool.size))
  const tail = (position % pool.size) + 1
  return { history, tail, visible: history * pool.size + tail }
}

export function gatedMLA(m: Model, l: Layer): Step {
  const heads = attentionHeads(m, l),
    window = l.attention === "SWA",
    pool = m.hy4!.flash?.pool
  const reuse = l.selection !== null && l.selection !== l.index
  const rows: Rows = [
    ["Q latent", String(m.qRank)],
    ["Q / K", `${heads} \\times ${m.width}`],
    ["KV latent", String(m.kvRank)],
    ["RoPE", String(m.rope)],
    ["V / 输出门", `${heads} \\times ${m.vHead}`],
    [attentionSink, String(heads)],
  ]
  if (window) rows.push(["窗口", String(m.window)])
  else {
    if (!reuse) rows.push(["索引头", `${m.indexHeads} \\times ${m.indexWidth}`])
    if (pool) rows.push(["每组位置", String(pool.size)], ["历史组上限", String(pool.groups - 1)])
    rows.push([reuse ? `位置来自 L${l.selection}` : "位置上限", String(m.budget)])
  }
  rows.push(["输出", String(m.dim)])
  const path = window
    ? `每个查询读取最近 ${m.window} 个位置，包含当前 Token。`
    : pool
      ? `IndexPool 每 ${pool.size} 个位置门控聚合出一个索引 Key，从历史中选至多 ${pool.groups - 1} 组，展开后加上当前组的可见位置。MLA 的 KV 保留逐位置粒度。`
      : reuse
        ? `复用 L${l.selection} 选出的 Top-K 位置，独立计算本层的 Q 和 KV。`
        : `本层计算 Top-K 索引，最多选择 ${m.budget} 个因果可见位置。`
  return {
    id: "attn",
    part: "csa",
    name: l.attention,
    sub: "Gated MLA",
    line: "",
    rows,
    body:
      path +
      `这里使用 ${attentionSink}。${sinkDescription}输出后逐通道门控再投影。` +
      (pool ? "输出经 RMSNorm 后写回。" : ""),
    formula:
      "y=" +
      (pool ? "\\operatorname{RMSNorm}" : "") +
      "\\big(W_o(\\sigma(W_g h)\\odot\\operatorname{MLA}_{\\mathcal I,b}(h))\\big)",
  }
}

export function gatedMLAGraph(m: Model, l: Layer, add: Add) {
  const heads = attentionHeads(m, l),
    pool = m.hy4!.flash?.pool
  const h = add("norm", "Normalized input", String(m.dim))
  const qr = add(
    "latent",
    "Q latent",
    String(m.qRank),
    { h },
    undefined,
    "c_q=\\operatorname{RMSNorm}(W_{qa}h)",
  )
  const q = add(
    "q",
    "Q + RoPE",
    heads + " \\times " + m.width,
    { qr },
    undefined,
    String.raw`\begin{gathered}[Q^C;Q^R]=W_{q,b}c_q\\Q=[Q^C;\operatorname{RoPE}(Q^R)]\end{gathered}`,
  )
  const kv = add(
    "kv",
    "MLA KV + RoPE",
    String(m.kvRank + m.rope),
    { h },
    undefined,
    "[\\operatorname{RMSNorm}(W_{kv}h);\\operatorname{RoPE}(W_kh)]",
  )
  let indices: Port
  if (l.attention === "SWA")
    indices = add(
      "window",
      "Causal window",
      "\\leq " + m.window,
      {},
      undefined,
      `\\mathcal I_t=[\\max(0,t-${m.window - 1}),t]`,
    )
  else if (l.selection !== null && l.selection !== l.index)
    indices = add("topk", "Top-K from L" + l.selection, "\\leq " + m.budget, {}, l.selection)
  else {
    const key = add(
      "index-key",
      "Index keys",
      "N \\times " + m.indexWidth,
      { h },
      undefined,
      pool
        ? String.raw`k^I_t=\operatorname{RMSNorm}(W^I_k h_t)`
        : String.raw`k^I_t=\operatorname{RoPE}(\operatorname{LayerNorm}(W^I_k h_t))`,
    )
    const keys = pool
      ? add(
          "pool",
          "Gated pooling",
          "\\lfloor N/" + pool.size + "\\rfloor \\times " + m.indexWidth,
          { key },
          undefined,
          String.raw`\begin{gathered}u_G=\sum_{t\in G}\alpha_t\odot V(k^I_t)\\k^I_G=\operatorname{RoPE}(\operatorname{Norm}(u_G))\end{gathered}`,
        )
      : key
    const weights = add("index-weights", "Head weights", String(m.indexHeads), { h }, undefined, "w=W_w h")
    const score = add(
      "index-score",
      "Indexer score",
      pool ? "\\lfloor N/" + pool.size + "\\rfloor" : "N",
      {
        qr,
        weights,
        key: keys,
      },
      undefined,
      flashMath.indexScore,
    )
    const top = add("topk", pool ? "Top groups" : "Top-K", "\\leq " + (pool ? pool.groups - 1 : m.budget), {
      score,
    })
    indices = pool
      ? add(
          "expand",
          "Expand + tail",
          "\\leq " + m.budget,
          { top },
          undefined,
          "\\mathcal I=\\bigcup_{g\\in\\mathrm{TopK}}G_g\\cup T",
        )
      : top
  }
  const score = add("attn-score", "Attention score", "H \\times K", { q, kv, indices })
  const sink = add("sink", attentionSink, String(heads))
  const prob = add("softmax", "Softmax", "H \\times K", { score, sink }, undefined, flashMath.sink)
  const weighted = add("reduce", "Weighted values", heads + " \\times " + m.vHead, { prob, kv })
  const gate = add("gate", "Gate projection", weighted.shape, { h })
  const out = add(
    "output-gate",
    "Sigmoid gate",
    weighted.shape,
    { weighted, gate },
    undefined,
    "u=\\sigma(g)\\odot a",
  )
  const y = add("out", "Output projection", String(m.dim), { out })
  if (pool) add("post-norm", "RMSNorm", y.shape, { y })
}

export function identityGraph(m: Model, step: Step, h: Port, add: Add) {
  const n = String(m.streams),
    d = String(m.dim)
  if (step.id === "read" || step.id === "mix") {
    const logits = add(
      "coeff",
      "iHC projection",
      String(2 * m.streams),
      { h },
      undefined,
      "[a;b]=W\\operatorname{vec}(X)/\\mathrm{rms}(X)",
    )
    const pre = add("ihc-pre", "Read gates", n, { logits }, undefined, "p=\\sigma(s_1 a+b_1)+\\varepsilon")
    add("weight", "Write gates", n, { logits }, undefined, "q=2\\sigma(s_2 b+b_2)+\\varepsilon")
    const reduced = add("collapse", "Weighted sum", d, { pre, h }, undefined, "u=\\sum_i p_i x_i")
    add("norm", "RMSNorm", d, { reduced })
  } else {
    const weight = add("ihc-post", "Write gates", n, {}, undefined, "q=2\\sigma(s_2 b+b_2)+\\varepsilon")
    const block = add("block", step.sub, d)
    const update = add("post", "Broadcast scale", dimension(m), { block, weight }, undefined, "u_j=q_j z")
    add("sum", "Residual add", dimension(m), { residual: h, update }, undefined, step.formula)
  }
}
