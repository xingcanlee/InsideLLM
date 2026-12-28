import type { Add, Port } from "../graph.ts"
import type { Step } from "../steps.ts"
import { inLoop, usesOffsetNorm, type Model, type Layer, type Phase } from "../model.ts"
import { gatedMLAGraph } from "./hunyuan.ts"
import { flashAttention, flashMath, groupedOutput } from "./flash.ts"
import { attentionPlan, deltaGate } from "./attention.ts"

export function attentionGraph(m: Model, l: Layer, step: Step, phase: Phase, raw: () => Port, add: Add) {
  const layout = attentionPlan(m, l)
  const d = String(m.dim)
  if (layout.gatedMLA) {
    gatedMLAGraph(m, l, add)
    return
  }
  if (m.flash) {
    flashAttention(m, l, phase, add)
    return
  }
  const a = l.attention
  const h = raw()
  if (a === "GDN" || a === "KDA") {
    const g = m.linear!
    const v = String(g.values * g.vWidth)
    const qkv = add("proj", "QKV", String(g.keys * g.kWidth * 2 + g.values * g.vWidth), { h })
    const conv = add(
      "conv",
      "Causal Conv1d",
      qkv.shape,
      { qkv },
      undefined,
      String.raw`u_t=\operatorname{SiLU}\!\left(\sum_{i=0}^{${g.kernel - 1}}w_i\odot x_{t-i}\right)`,
    )
    const outputGate = deltaGate(m, l).tex
    const channel = a === "KDA"
    const decay = channel
      ? String.raw`${m.kimi!.gateFloor}\,\sigma(e^A(a_t+d))`
      : String.raw`-e^A\operatorname{softplus}(a_t+d)`
    const update = String.raw`${g.betaScale === 2 ? "2" : ""}\sigma(b_t)`
    const delta = add(
      "delta",
      a === "KDA" ? "Channel Delta" : "Gated Delta",
      v,
      {
        conv,
        state: add("state", "Previous state", `${g.values} \\times ${g.kWidth} \\times ${g.vWidth}`),
        gates: add(
          "gates",
          "Decay + beta",
          a === "KDA" ? `${g.values} \\times (${g.kWidth}+1)` : String(g.values * 2),
          { h },
          undefined,
          String.raw`\begin{gathered}\log\alpha_t=${decay}\\\beta_t=${update}\\\bar S_t=${channel ? "\\mathrm{diag}(\\alpha_t)" : "\\alpha_t"}S_{t-1}\end{gathered}`,
        ),
      },
      undefined,
      String.raw`\begin{gathered}e_t=v_t-\bar S_t^\top k_t\\ S_t=\bar S_t+\beta_t k_t e_t^\top\\ o_t=S_t^\top q_t\end{gathered}`,
    )
    add("out", "Output projection", d, {
      x: add(
        "gate",
        "Norm + Gate",
        v,
        { delta, z: add("z", "Z projection", v, { h }) },
        undefined,
        String.raw`x_t=\operatorname{RMSNorm}(o_t)\odot ${outputGate}(z_t)`,
      ),
    })
    return
  }
  const qr = m.qRank
    ? add(
        "latent",
        "Q latent",
        String(m.qRank),
        { h },
        undefined,
        String.raw`r=\operatorname{RMSNorm}(W_{q,a}h)`,
      )
    : h
  const grouped = layout.grouped
  const qShape = m.heads + " \\times " + m.width,
    kvShape = m.kvHeads + " \\times " + m.width
  const project = (name: "Q" | "K" | "V", shape: string) => {
    const projection = add(
      name === "V" ? "v" : name + "proj",
      name + (m.qkvBias ? " projection + bias" : " projection"),
      shape,
      { h },
      undefined,
      `${name}=W_{${name}}h${m.qkvBias ? `+b_{${name}}` : ""}`,
    )
    if (name === "V") return projection
    if (m.qkNorm === "none") return projection
    return add(
      name + "norm",
      name + " RMSNorm",
      shape,
      { projection },
      undefined,
      usesOffsetNorm(m)
        ? `(1+\\gamma)\\odot ${name}/\\mathrm{rms}(${name})`
        : m.qkNorm === "layer"
          ? `\\operatorname{RMSNorm}(\\operatorname{vec}(${name}))`
          : undefined,
    )
  }
  const q = grouped
    ? add("q", "Q RoPE", qShape, { q: project("Q", qShape) })
    : layout.noPE
      ? add("q-nope", "Q NoPE", qShape, { qr }, undefined, "Q=[Q^C;Q^S]=W_{q,b}r")
      : add(
          "q",
          "Q + RoPE",
          qShape,
          { qr },
          undefined,
          m.kvRank
            ? String.raw`\begin{gathered}[Q^C;Q^R]=W_{q,b}r\\Q=[Q^C;\operatorname{RoPE}(Q^R)]\end{gathered}`
            : String.raw`Q=\operatorname{RoPE}_{${m.rope}}(\operatorname{Norm}(W_{q,b}r))`,
        )
  const kv = grouped
    ? add("kv", "K RoPE", kvShape, { k: project("K", kvShape) })
    : add(
        "kv",
        m.kvRank ? "KV latent" : m.window ? "Window KV" : "Grouped KV",
        m.kvRank ? String(m.kvRank + layout.keyWidth) : m.kvHeads + " \\times " + m.width,
        { h },
        undefined,
        m.kvRank
          ? String.raw`\begin{gathered}c=\operatorname{RMSNorm}(W_{DKV}h)\\ C=[c;${layout.noPE ? "W_{KS}h" : "\\operatorname{RoPE}(W_{KR}h)"}]\end{gathered}`
          : String.raw`\begin{gathered}v=\operatorname{RMSNorm}(W_{kv}h)\\C=\operatorname{RoPE}_{${m.rope}}(v)\end{gathered}`,
      )
  const v = grouped ? project("V", kvShape) : kv
  const read: Record<string, Port> = grouped ? { q, k: kv } : { q, kv }
  if (l.ratio) {
    const latent = add(
      "compress",
      "Compress " + l.ratio,
      String(m.width),
      { h },
      undefined,
      String.raw`\begin{gathered}\alpha_{j,c}=\frac{e^{g_{j,c}}}{\sum_{i\in G_m}e^{g_{i,c}}}\\z_{m,c}=\sum_{j\in G_m}\alpha_{j,c}x_{j,c}\end{gathered}`,
    )
    read.cache = add(
      "cache",
      "Rotated KV cache",
      "N \\times " + m.width,
      { latent },
      undefined,
      String.raw`C_m=\operatorname{RoPE}_{${m.rope}}(\operatorname{RMSNorm}(z_m))`,
    )
  }
  if (a === "MSA" || a === "QSA") {
    const qsa = a === "QSA",
      blocks = layout.blocks!
    const query = add(
      "index-q",
      "Indexer Q",
      `${m.indexHeads} \\times ${m.indexWidth}`,
      { h },
      undefined,
      String.raw`q^I_t=\operatorname{RoPE}_t(\operatorname{Norm}(W^I_q h_t))`,
    )
    const key = add(
      "index-key",
      qsa ? "Compressed keys" : "Index keys",
      `${qsa ? "B" : "N"} \\times ${qsa ? m.gated!.indexKV : m.indexHeads} \\times ${m.indexWidth}`,
      { h },
      undefined,
      qsa
        ? String.raw`\begin{gathered}u_b=\frac{1}{${m.blockSize}}\sum_{j\in b}W^I_k h_j\\ k^I_b=\operatorname{RoPE}_{\min b}(\operatorname{Norm}(u_b))\end{gathered}`
        : String.raw`k^I_t=\operatorname{RoPE}_t(\operatorname{Norm}(W^I_k h_t))`,
    )
    const score = add(
      "index-score",
      qsa ? "Block score" : "Block max",
      qsa ? "B" : `${m.indexHeads} \\times B`,
      { query, key },
      undefined,
      qsa
        ? String.raw`s_b=\sum_{r=1}^{${m.indexHeads}}\operatorname{ReLU}((q^I_r)^\top k^I_b)`
        : step.formula,
    )
    const selected = add(
      "topk",
      "Top blocks",
      qsa ? `\\leq ${blocks}` : `${m.indexHeads} \\times k`,
      { score },
      undefined,
      String.raw`\mathcal I=\operatorname{TopK}(s,k),\quad k\leq ${blocks}`,
    )
    read.indices = add(
      "visible",
      qsa ? "Expand + tail" : "Local + causal",
      "K",
      { selected },
      undefined,
      qsa
        ? String.raw`\begin{gathered}\Omega_t=\bigcup_{b\in\mathcal I} b\cup T_t\\|T_t|=(t+1)\bmod ${m.blockSize}\end{gathered}`
        : String.raw`\Omega_t=\left(\bigcup_{b\in\mathcal I} b\cup b_t\right)\cap[0,t]`,
    )
  }
  if (a === "DSA" && l.selection !== null && l.selection !== l.index) {
    read.indices = add("topk", "Top-K from L" + l.selection, "\\leq " + m.budget, {}, l.selection)
  } else if (a === "CSA" || a === "DSA") {
    const shape = "N \\times " + m.indexWidth
    const projected = add(
      "index-key",
      layout.noPE ? "Index K NoPE" : "Index keys",
      shape,
      { x: h },
      undefined,
      layout.noPE
        ? "k^I_j=W^I_k h_j"
        : a === "CSA"
          ? String.raw`k^I_m=\operatorname{Compress}_I(h_{G_m})`
          : String.raw`k^I_j=\operatorname{RoPE}(\operatorname{Norm}(W^I_k h_j))`,
    )
    const layerNorm = layout.indexNorm === "layernorm"
    const key = layout.noPE
      ? add(
          "index-norm",
          layerNorm ? "LayerNorm + bias" : "K RMSNorm",
          shape,
          { x: projected },
          undefined,
          layerNorm ? "k=\\gamma\\odot\\frac{x-\\mu}{\\sqrt{\\sigma^2+\\varepsilon}}+b" : undefined,
        )
      : projected
    const score = add("index-score", "Indexer score", "N", { qr, key }, undefined, flashMath.indexScore)
    read.indices = add("topk", "Top-K", "\\leq " + m.budget, { score })
  }
  const score = add("attn-score", "Attention score", "H \\times K", read)
  const prob = add(
    "softmax",
    "Softmax",
    "H \\times K",
    { score },
    undefined,
    m.modelType === "deepseek_v4" ? flashMath.sink : undefined,
  )
  const weighted = add("reduce", "Weighted values", m.heads + " \\times " + (m.vHead || m.width), {
    prob,
    ...(grouped ? { v } : { kv }),
    ...(read.cache ? { cache: read.cache } : {}),
  })
  const out = layout.outputGate
    ? add("output-gate", "Output gate", weighted.shape, {
        weighted,
        gate: add("gate", "Gate projection", weighted.shape, { h }),
      })
    : weighted
  if (step.outputProjection) groupedOutput(m, out, add)
  else add("out", "Output projection", d, { out })
  if (inLoop(m, l)) {
    const second = add("pass-input", "Pass 2 input", d)
    const local = add("pass-window", "Local KV", `${m.loop!.window} \\times ${kv.shape}`, { second })
    const saved = add("saved", "Pass 1 sparse KV", `K \\times ${kv.shape}`, { kv, indices: read.indices })
    const query = add(
      "pass-q",
      "Pass 2 query",
      qShape,
      { second },
      undefined,
      String.raw`\begin{gathered}r_2=\operatorname{RMSNorm}(W_{q,a}h_2)\\Q_2=\operatorname{RoPE}_{${m.rope}}(W_{q,b}r_2)\end{gathered}`,
    )
    const banks = add("banks", "Joint KV", "(K+W) \\times " + kv.shape, { saved, local })
    const scores = add("pass-score", "Recompute scores", "H \\times (K+W)", { query, banks })
    const joint = add(
      "joint",
      "Joint softmax",
      scores.shape,
      { scores },
      undefined,
      String.raw`a=\operatorname{softmax}([s_{2\to1};s_{2,W}])`,
    )
    const result = add(
      "pass-values",
      "Weighted values",
      weighted.shape,
      { joint, banks },
      undefined,
      String.raw`x^{(2)}=\sum_{j}a_j [V_1[\mathcal I];V_{2,W}]_j`,
    )
    add("pass-out", "Pass 2 output", d, { result })
  }
}
