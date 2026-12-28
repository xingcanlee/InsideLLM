import { attentionSink } from "./terms.ts"
import type { Layer, Model, Phase } from "../model.ts"
import type { Add, Port } from "../graph.ts"

export function cedSection(m: Model, l: Layer) {
  if (!m.flash || l.draft) return
  const split = m.flash.decoderStart
  const decoder = l.index >= split
  const first = decoder ? split : 0
  const last = decoder ? m.layers.length - 1 : split - 1
  return {
    decoder,
    first,
    last,
    name: decoder ? "解码器" : "因果编码器",
    span: `L${first}–L${last}`,
  }
}

export function sharing(m: Model, l: Layer) {
  const indexOnly = l.attention === "DSA" && l.selection !== null
  const indexed = l.attention === "CSA2" || indexOnly
  const producer = indexed && l.kv === l.index
  const publishes = producer && l.index === m.candidate?.source
  const localIndex = indexed && l.selection === l.index
  const reuseKV = indexed && !indexOnly && !producer
  return {
    indexed,
    indexOnly,
    producer,
    publishes,
    reselect: reuseKV && localIndex,
    localIndex,
    reuseKV,
    reuseTopK: indexed && !localIndex,
    kv: l.kv,
    index: l.selection,
    candidate: l.candidates,
  }
}
export function outputProjection(m: Model) {
  const { outputGroups: groups, outputRank: rank } = m.spec
  if (!groups || !rank) throw Error("Missing output projection for " + m.id)
  const heads = m.heads / groups,
    width = heads * m.width,
    joined = groups * rank
  return { groups, heads, width, rank, joined, parameters: joined * (width + m.dim) }
}
export function draftContext(m: Model, l: Layer) {
  const s = m.spark!
  return {
    name: "DS" + l.index,
    block: s.block,
    targets: s.targets.map((n) => "L" + n).join(" / "),
    stages: m.draft.map((d) => "DS" + d.index).join(" / "),
    window: m.window,
  }
}
export const flashMath = {
  inverse: String.raw`O=\operatorname{RoPE}^{-1}(AV)`,
  indexScore: String.raw`s_j=\sum_i w_i\operatorname{ReLU}((q_i^I)^\top k^I_j)`,
  sink: String.raw`a_{ij}=\frac{e^{s_{ij}}}{e^{b_i}+\sum_k e^{s_{ik}}}`,
  group: String.raw`u_g=W_{o,a}^{(g)}\operatorname{vec}(O_g)`,
  out: String.raw`y=W_{o,b}[u_1;\ldots;u_G]`,
  weight: String.raw`q=2\sigma(\alpha z+b)`,
  next: String.raw`p'=\sigma(\alpha z+b)+\varepsilon`,
  dot: String.raw`s_j=\frac{\langle\hat x_j\odot w_{q,j},\hat k_j\odot w_{k,j}\rangle}{\sqrt d}`,
  route: String.raw`s=\sqrt{\operatorname{softplus}(W_r h)}`,
  select: String.raw`\mathcal I=\operatorname{TopK}(s+b)`,
  confidence: String.raw`c=W_c[h;e]`,
  accept: String.raw`p_{\mathrm{accept}}=\sigma(c)`,
}

// Each source publishes long KV and an independent index key from the same pre-RoPE latent.
export function flashAttention(m: Model, l: Layer, phase: Phase, add: Add) {
  const plan = sharing(m, l)
  const d = String(m.dim),
    k = String(m.width),
    q = `${m.heads} \\times ${m.width}`,
    win = `W \\times ${m.width}`
  function windowProjection(h: Port, context = false) {
    const kp = add(
      "kvproj",
      "Window Wkv",
      k,
      { h },
      undefined,
      context ? String.raw`v=W_{kv}x_{\rm main}` : "v=W_{kv}h",
    )
    const kn = add("kvnorm", "KV RMSNorm", k, { x: kp })
    return add(
      "kv-rope",
      "KV RoPE",
      k,
      { x: kn },
      undefined,
      String.raw`k=\operatorname{RoPE}_{${m.rope}}(v_n)`,
    )
  }
  if (l.draft && phase === "prefill") {
    const main = add("main", "Context projection", d)
    const kv = windowProjection(main, true)
    add("cache", `DS${l.index} cache write`, win, { kv })
    return
  }
  const h = add("norm", "Normalized input", d)
  const latent = add("latent", "Q latent", String(m.qRank), { h }, undefined, "r=W_{q,a}h")
  const qr = add("qnorm", "Q RMSNorm", latent.shape, { x: latent })
  const proj = add("qproj", "Q projection", q, { qr }, undefined, "Q=W_{q,b}r_{n}")
  const query = add("q", "Q RoPE", q, { proj }, undefined, "Q'=\\operatorname{RoPE}(Q)")
  const kv = add("kv", l.draft ? "Draft KV" : "Window KV", l.draft ? `${m.spark!.block} \\times ${k}` : win, {
    x: windowProjection(h),
  })
  const parts: Record<string, Port> = { kv }
  if (l.draft)
    parts.context = add(
      "context",
      `DS${l.index} context KV`,
      win,
      {},
      undefined,
      String.raw`C_i=\operatorname{KV}_i(x_{\rm main})`,
    )
  if (plan.indexed) {
    let z: Port | undefined
    if (plan.producer)
      z = add(
        "compress",
        l.ratio === 1 ? "Long Wkv" : "Compress " + l.ratio,
        k,
        { h },
        undefined,
        l.ratio === 1
          ? String.raw`Z=\operatorname{Norm}(W_{kv}h)`
          : String.raw`Z=\operatorname{Norm}(\operatorname{Pool}(W_{kv}h,W_g h))`,
      )
    parts.cache = z
      ? add(
          "cache",
          "Long KV RoPE",
          "N \\times " + k,
          { latent: z },
          undefined,
          String.raw`K_{\rm long}=\operatorname{RoPE}(Z)`,
        )
      : add("cache", "KV from L" + plan.kv, "N \\times " + k, {}, plan.kv!)
    const budget = "\\leq " + m.budget
    if (plan.localIndex) {
      const width = String(m.indexWidth)
      const indexQ = add(
        "index-q",
        "Index Q RoPE",
        m.indexHeads + " \\times " + width,
        { qr },
        undefined,
        String.raw`Q_I=\operatorname{RoPE}(W_I r_n)`,
      )
      const weights = add(
        "index-weights",
        "Head weights",
        String(m.indexHeads),
        { h },
        undefined,
        String.raw`w=\frac{W_w h}{\sqrt{H_I d_I}}`,
      )
      const key = z
        ? add(
            "index-key",
            "K norm + RoPE",
            "N \\times " + width,
            { x: add("wk", "Index Wk", width, { latent: z }, undefined, "k_I=W_k Z") },
            undefined,
            String.raw`K_I=\operatorname{RoPE}(\operatorname{RMSNorm}(k_I))`,
          )
        : add("index-key", "Index keys L" + plan.kv, "N \\times " + width, {}, plan.kv!)
      const inputs: Record<string, Port> = { indexQ, weights, key }
      if (plan.reselect)
        inputs.candidates = add(
          "candidates",
          "Candidates L" + plan.candidate,
          "\\leq " + m.candidate!.blocks,
          {},
          plan.candidate!,
        )
      const score = add(
        "index-score",
        "Indexer score",
        "N",
        inputs,
        undefined,
        plan.reselect
          ? String.raw`\begin{gathered}${flashMath.indexScore}\\ j\in\bigcup_{B\in\mathcal B} B\end{gathered}`
          : flashMath.indexScore,
      )
      parts.indices = add("topk", "Top-K", budget, { score })
      if (plan.publishes)
        add(
          "blocks",
          "Candidate pool",
          "\\leq " + m.candidate!.blocks,
          { score },
          undefined,
          String.raw`\begin{gathered}s_B=\max_{j\in B}s_j\\\mathcal B=\operatorname{TopK}_{${m.candidate!.blocks}}((s_B)_B)\end{gathered}`,
        )
    } else parts.indices = add("topk", "Top-K from L" + plan.index, budget, {}, plan.index!)
  }
  const visible =
    plan.indexed || l.draft
      ? add(
          "visible",
          l.draft ? "Window + draft" : "Window + slots",
          "K \\times " + k,
          parts,
          undefined,
          l.draft ? String.raw`KV=[C_i;KV_{\rm draft}]` : String.raw`KV=[KV_{\rm win};KV_{\mathcal I}]`,
        )
      : kv
  const scores = add("attn-score", "Attention score", "H \\times K", { q: query, kv: visible })
  const sink = add("sink", attentionSink, String(m.heads), {}, undefined, String.raw`b\in\mathbb R^{H}`)
  const prob = add("softmax", "Softmax", scores.shape, { scores, sink }, undefined, flashMath.sink)
  const values = add("reduce", "Weighted values", q, { prob, kv: visible })
  const inverse = add("inverse", "Inverse RoPE", q, { values }, undefined, flashMath.inverse)
  groupedOutput(m, inverse, add)
}

// V4 folds inverse RoPE into the grouped projection. V4.1 shows it separately.
export function groupedOutput(m: Model, values: Port, add: Add) {
  const o = outputProjection(m)
  const grouped = add(
    "wo-a",
    "Grouped Wo A",
    o.groups + " \\times " + o.rank,
    { [values.node]: values },
    undefined,
    values.node === "inverse"
      ? flashMath.group
      : String.raw`\begin{gathered}${flashMath.inverse}\\${flashMath.group}\end{gathered}`,
  )
  add("out", "Wo B", String(m.dim), { out: grouped }, undefined, flashMath.out)
}
