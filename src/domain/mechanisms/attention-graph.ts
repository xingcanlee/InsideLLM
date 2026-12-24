import type { Add, Port } from "../graph.ts"
import type { Step } from "../steps.ts"
import { inLoop, type Model, type Layer, type Phase } from "../model.ts"
import { gatedMLAGraph } from "./hunyuan.ts"
import { flashAttention } from "./flash.ts"
import { attentionPlan } from "./attention.ts"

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
    const conv = add("conv", "Causal Conv1d", qkv.shape, { qkv })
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
        ),
      },
      undefined,
      a === "KDA" ? step.formula : undefined,
    )
    add("out", "Output projection", d, {
      x: add("gate", "Norm + Gate", v, { delta, z: add("z", "Z projection", v, { h }) }),
    })
    return
  }
  const qr = m.qRank ? add("latent", "Q latent", String(m.qRank), { h }) : h
  const grouped = layout.grouped
  const qShape = m.heads + " \\times " + m.width,
    kvShape = m.kvHeads + " \\times " + m.width
  const project = (name: "Q" | "K", shape: string) => {
    const projection = add(name + "proj", name + (m.qkvBias ? " projection + bias" : " projection"), shape, {
      h,
    })
    if (m.qkNorm === "none") return projection
    return add(
      name + "norm",
      name + " RMSNorm",
      shape,
      { projection },
      undefined,
      m.swigluOai || m.gated
        ? `(1+\\gamma)\\odot ${name}/\\mathrm{rms}(${name})`
        : m.qkNorm === "layer"
          ? `\\operatorname{RMSNorm}(\\operatorname{vec}(${name}))`
          : undefined,
    )
  }
  const q = grouped
    ? add("q", "Q RoPE", qShape, { q: project("Q", qShape) })
    : layout.noPE
      ? add("q-nope", "Q NoPE", qShape, { qr })
      : add("q", "Q + RoPE", qShape, { qr })
  const kv = grouped
    ? add("kv", "K RoPE", kvShape, { k: project("K", kvShape) })
    : add(
        "kv",
        m.kvRank ? "KV latent" : m.window ? "Window KV" : "Grouped KV",
        m.kvRank ? String(m.kvRank + layout.keyWidth) : m.kvHeads + " \\times " + m.width,
        { h },
      )
  const v = grouped ? add("v", m.qkvBias ? "V projection + bias" : "V projection", kvShape, { h }) : kv
  const read: Record<string, Port> = grouped ? { q, k: kv } : { q, kv }
  if (l.ratio) {
    const latent = add("compress", "Compress " + l.ratio, String(m.width), { h })
    read.cache = add("cache", "Rotated KV cache", "N \\times " + m.width, { latent })
  }
  if (a === "MSA" || a === "QSA") {
    const qsa = a === "QSA",
      blocks = layout.blocks!
    const query = add("index-q", "Indexer Q", `${m.indexHeads} \\times ${m.indexWidth}`, { h })
    const key = add(
      "index-key",
      qsa ? "Compressed keys" : "Index keys",
      `N \\times ${qsa ? m.gated!.indexKV : m.indexHeads} \\times ${m.indexWidth}`,
      { h },
    )
    const score = add(
      "index-score",
      qsa ? "Block score" : "Block max",
      qsa ? "B" : `${m.indexHeads} \\times B`,
      { query, key },
      undefined,
      qsa ? undefined : step.formula,
    )
    const selected = add(
      "topk",
      "Top blocks",
      qsa ? `\\leq ${blocks}` : `${m.indexHeads} \\times k`,
      { score },
      undefined,
      String.raw`\mathcal I=\operatorname{TopK}(s,k),\quad k\leq ${blocks}`,
    )
    read.indices = add("visible", qsa ? "Expand + tail" : "Local + causal", "K", { selected })
  }
  if (a === "DSA" && l.selection !== null && l.selection !== l.index) {
    read.indices = add("topk", "Top-K from L" + l.selection, "\\leq " + m.budget, {}, l.selection)
  } else if (a === "CSA" || a === "DSA") {
    const shape = "N \\times " + m.indexWidth
    const projected = add("index-key", layout.noPE ? "Index K NoPE" : "Index keys", shape, { x: h })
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
    const score = add("index-score", "Indexer score", "N", { qr, key })
    read.indices = add("topk", "Top-K", "\\leq " + m.budget, { score })
  }
  const score = add("attn-score", "Attention score", "H \\times K", read)
  const prob = add("softmax", "Softmax", "H \\times K", { score })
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
  add("out", "Output projection", d, { out })
  if (inLoop(m, l)) {
    const second = add("pass-input", "Pass 2 input", d)
    const local = add("pass-window", "Local KV", `${m.loop!.window} \\times ${kv.shape}`, { second })
    const saved = add("saved", "Pass 1 sparse KV", `K \\times ${kv.shape}`, { kv, indices: read.indices })
    const query = add("pass-q", "Pass 2 query", qShape, { second })
    const banks = add("banks", "Joint KV", "(K+W) \\times " + kv.shape, { saved, local })
    const scores = add("pass-score", "Recompute scores", "H \\times (K+W)", { query, banks })
    const joint = add(
      "joint",
      "Joint softmax",
      scores.shape,
      { scores },
      undefined,
      "a=\\operatorname{softmax}([s_1;s_{2,W}])",
    )
    const result = add(
      "pass-values",
      "Weighted values",
      weighted.shape,
      { joint, banks },
      undefined,
      step.formula,
    )
    add("pass-out", "Pass 2 output", d, { result })
  }
}
