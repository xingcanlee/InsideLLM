import { gatedMLAGraph, identityGraph } from "./mechanisms/hunyuan.ts"
import { classify, logicalShape, type OperatorKind, type RepeatGroup } from "./mechanisms/operators.ts"
import { flashAttention, flashMath } from "./mechanisms/flash.ts"
import {
  attnRes,
  latentWidth,
  expertWidth,
  gatedShared,
  inLoop,
  dimension,
  label,
  type Model,
  type Layer,
  type Phase,
} from "./model.ts"
import { isFFN, isRead, type Step } from "./steps.ts"

export type Add = (
  id: string,
  name: string,
  shape: string,
  inputs?: Op["inputs"],
  source?: number,
  formula?: string,
) => Port

export type Port = { node: string; port: string; shape: string }
export type Op = {
  kind: OperatorKind
  repeat?: RepeatGroup
  id: string
  name: string
  inputs: Record<string, Port>
  outputs: Record<string, string>
  sourceLayer?: number
  formula?: string
}
export type Layout = {
  paper?: boolean
  width: number
  height: number
  nodes: [number, number][]
  lines: string[]
}
export const size = { width: 160, height: 102 }

export function validateGraph(ops: Op[]) {
  const seen = new Map<string, Op>()
  for (const op of ops) {
    if (!op.id || seen.has(op.id)) throw Error("Duplicate node " + op.id)
    if (
      !Object.values(op.outputs).length ||
      Object.values(op.outputs).some((x) => !x || x.includes("undefined"))
    )
      throw Error("Invalid output " + op.id)
    for (const [name, ref] of Object.entries(op.inputs)) {
      const from = seen.get(ref.node)
      const expected = from && ref.port === "out" ? logicalShape(from) : from?.outputs[ref.port]
      if (!ref.shape || expected !== ref.shape)
        throw Error("Invalid upstream port or shape " + op.id + "." + name)
    }
    seen.set(op.id, op)
  }
  const groups = new Set(ops.flatMap((op) => (op.repeat ? [op.repeat] : [])))
  for (const group of groups) {
    const members = ops.filter((op) => op.repeat === group)
    if (
      !Number.isInteger(group.count) ||
      group.count < 1 ||
      members.length !== group.members.length ||
      !group.members.includes(group.output) ||
      group.members.some((id) => seen.get(id)?.repeat !== group) ||
      new Set(group.members).size !== members.length
    )
      throw Error("Invalid repeat group " + group.label)
  }
}

function ffnSource(l: Layer, step: Step) {
  if (isFFN(step)) return "Attention pre-mix"
  return l.index ? (l.draft ? "DS" : "L") + (l.index - 1) + " FFN" : "Initial pre-mix"
}

export function graphFor(m: Model, l: Layer, step: Step, phase: Phase) {
  const ops: Op[] = []
  function add(
    id: string,
    name: string,
    shape: string,
    inputs: Op["inputs"] = {},
    sourceLayer?: number,
    formula?: string,
  ): Port {
    ops.push({
      id,
      kind: classify(step.part, id, inputs, sourceLayer),
      name,
      inputs,
      outputs: { out: shape },
      sourceLayer,
      formula,
    })
    return { node: id, port: "out", shape }
  }
  const x = () => add("x", "Input", dimension(m))
  const d = String(m.dim),
    raw = () => add("norm", m.gated ? "Gated mean" : "Normalized input", d)
  const s = m.spark
  switch (step.part) {
    case "draft": {
      if (step.id === "taps") {
        const inputs = s!.targets.map((i) =>
          add("mean" + i, "L" + i + " stream mean", d, {
            x: add("tap" + i, "L" + i + " input", dimension(m), {}, i),
          }),
        )
        const cat = add(
          "cat",
          "Concat",
          String(m.dim * inputs.length),
          Object.fromEntries(inputs.map((p, i) => ["part" + i, p])),
        )
        add("main", "Main RMSNorm", d, { x: add("proj", "Main projection", d, { x: cat }) })
      } else {
        const h = add("collapse", "Readout", d, { x: x() })
        const logits = add("logits", "LM head", "vocab", { h: add("norm", "RMSNorm", d, { h }) })
        const e = add("markov", "Markov embed", String(s!.rank), { id: add("prev", "Previous token", "1") })
        const bias = add("bias", "Markov head", "vocab", { e })
        add("sample", "Sample", "1", { logits: add("sum", "Logits + bias", "vocab", { logits, bias }) })
        const logit = add(
          "confidence",
          "Confidence logit",
          "1",
          {
            x: add("concat", "Concat", String(m.dim + s!.rank), { h, e }),
          },
          undefined,
          flashMath.confidence,
        )
        add("accept", "Sigmoid", "1", { logit }, undefined, flashMath.accept)
      }
      break
    }
    case "engram": {
      if (l.ple && m.gated) {
        const g = m.gated,
          h = x()
        const ids = add("hash", "N-gram hash", String((g.max - 1) * g.heads))
        const e = add("table", "Embedding", String(g.pleWidth), { ids })
        const gate = add(
          "gate",
          "PLE gate",
          String(m.streams),
          {
            h,
            key: add("ple-key", "Key projection", dimension(m), { e }),
          },
          undefined,
          "g_i=\\sigma(\\operatorname{sgn}(s_i)\\sqrt{\\max(|s_i|,10^{-6})})",
        )
        const v = add("gated-value", "Gated value", dimension(m), {
          gate,
          value: add("ple-value", "Value projection", d, { e }),
        })
        const conv = add("ple-conv", "Conv1d + SiLU", dimension(m), {
          x: add("ple-norm", "RMSNorm", dimension(m), { x: v }),
        })
        add("update", "Residual add", dimension(m), { h, v, conv }, undefined, step.formula)
        break
      }
      const h = x(),
        mem = m.memory!,
        n = mem.heads * (mem.max - 1)
      const ids = add("hash", "N-gram hash", String(n))
      const lookup = add("table", "Embedding", n + " \\times " + mem.width, { ids })
      const flat = add("flat", m.hy4 ? "Lookup RMSNorm" : "Flatten", String(n * mem.width), { lookup })
      const kv = add("kv", "Wkv", String(5 * m.dim), { flat })
      const key = add("key", "Split K", dimension(m), { kv })
      const v = add(
        "value",
        m.hy4 ? "V RMSNorm" : "Shared V",
        d,
        { kv },
        undefined,
        m.hy4 ? "v=\\operatorname{RMSNorm}(V)" : undefined,
      )
      const channel = add(
        "channel",
        "Channel weights",
        dimension(m),
        {},
        undefined,
        "w_j=w_{q,j}\\odot w_{k,j}",
      )
      const score = add("dot", "Weighted dot", "4", { h, key, channel }, undefined, flashMath.dot)
      const root = add("sqrt", "Signed sqrt", "4", { score })
      const mask = add("mask", m.hy4 ? "Valid hash" : "Token mask", "1")
      const gate = m.hy4
        ? add("gate", "Sigmoid", "4", { x: root }, undefined, "g_j=\\sigma(s'_j)")
        : add("gate", "Sigmoid + mask", "4", { x: root, mask })
      const updateGate = m.hy4
        ? add("offset", "Channel offset", dimension(m), { gate, mask }, undefined, "u_j=m(g_j+s_j)")
        : gate
      add(
        "update",
        "Residual add",
        dimension(m),
        { h, gate: updateGate, v },
        undefined,
        m.hy4 ? "x'_j=x_j+u_j\\odot v" : undefined,
      )
      break
    }
    case "mhc": {
      const h = x(),
        part = isFFN(step) ? "FFN" : l.attention
      if (m.hy4) {
        identityGraph(m, step, h, add)
        break
      }
      if (m.kimi) {
        const { boundary, blocks: n } = attnRes(m, l, isFFN(step))
        if (isRead(step)) {
          if (!n) {
            add("norm", "RMSNorm", d, { x: h })
            break
          }
          const blocks = add("stored-blocks", "Stored blocks", n + " \\times " + d)
          const bank = add("bank", "Block stack", n + 1 + " \\times " + d, { blocks, h })
          const scores = add("depth", "RMSNorm + score", String(n + 1), { bank })
          const probs = add("softmax", "Depth softmax", scores.shape, { scores })
          const mix = add("attnres", "AttnRes", d, { bank, probs }, undefined, "r=B^\\top p")
          add("norm", "RMSNorm", d, { x: mix })
        } else {
          const z = add("block", part + " output", d)
          if (boundary) {
            add("store", "Save prefix", d, { h })
            add("start", "New prefix", d, { z })
          } else add("sum", "Add", d, { residual: h, update: z })
        }
        break
      }
      if (m.gated) {
        const normalized = add(
          "branch-norm",
          "Branch RMSNorm",
          dimension(m),
          { x: h },
          undefined,
          "\\hat x_i=(1+\\gamma_i)\\odot x_i/\\mathrm{rms}(x_i)",
        )
        if (isRead(step)) {
          const low = add(
            "hc-down",
            "Down + SiLU",
            String(m.gated.rank),
            { normalized },
            undefined,
            "u=\\operatorname{SiLU}(W_d\\hat x/4)",
          )
          const gate = add("hc-up", "Up + Sigmoid", dimension(m), { low }, undefined, "g=\\sigma(W_u u)")
          add("reduce", "Gated mean", d, { gate, normalized }, undefined, step.formula)
        } else {
          const weight = add(
            "weight",
            "Inject gate",
            String(m.streams),
            { normalized },
            undefined,
            "q=2\\sigma(W\\hat x/4)",
          )
          const update = add("post", "Scale", dimension(m), { weight, z: add("block", part + " output", d) })
          add("sum", "Add", dimension(m), { h, update }, undefined, step.formula)
        }
        break
      }
      if (isRead(step)) {
        let r = h
        if (m.streams > 1) {
          const pre = m.flash ? add("pre", ffnSource(l, step), "4") : add("pre", "Pre-mix", "4", { h })
          r = add("reduce", "Weighted sum", d, { h, pre })
        }
        add("norm", "RMSNorm", d, { x: r }, undefined, m.swigluOai ? step.formula : undefined)
      } else {
        const z = add("block", part + " output", d)
        let a = h,
          b = z
        if (m.streams > 1) {
          const coeff = add("coeff", "Mix projection", "24", { h })
          const comb = add("comb", "Sinkhorn", "4 \\times 4", { coeff })
          a = add("mix", "Residual mix", dimension(m), { h, comb })
          b = add("post", "Post scaling", dimension(m), {
            z,
            weights: add(
              "weight",
              m.flash ? "Scaled sigmoid" : "Post",
              "4",
              { coeff },
              undefined,
              m.flash ? flashMath.weight : undefined,
            ),
          })
          if (m.flash) add("next", "Next pre-mix", "4", { coeff }, undefined, flashMath.next)
        }
        add("sum", "Add", dimension(m), { residual: a, update: b })
      }
      break
    }
    case "moe": {
      const latent = latentWidth(m),
        limit = m.flash?.limit ?? (l.experts ? m.hy4?.limit : undefined)
      const h = raw(),
        width = String(expertWidth(m, l)),
        k = String(l.intermediate)
      let weights: Port | undefined,
        hidden = h
      if (l.experts) {
        const scores = add(
          "router",
          m.flash ? "Sqrt-Softplus" : m.router === "sigmoid" ? "Sigmoid router" : "Router",
          String(l.experts),
          { h },
          undefined,
          m.flash
            ? flashMath.route
            : m.router === "sigmoid"
              ? "s=\\sigma(W_r h)"
              : m.router === "softmax"
                ? "s=W_r h"
                : undefined,
        )
        const indices = l.hash
          ? add("table", "Token lookup", String(l.top), { token: add("token", "Token ID", "1") })
          : add(
              "top",
              m.flash || m.router === "sigmoid" ? "Biased Top-K" : "Select Top-K",
              String(l.top),
              { scores },
              undefined,
              m.flash || m.router === "sigmoid" ? flashMath.select : undefined,
            )
        weights = add(
          "weights",
          "Normalize & scale",
          String(l.top),
          { scores, indices },
          undefined,
          m.flash || m.router === "sigmoid"
            ? String.raw`w_i=${m.scale}s_i/\sum_{j\in\mathcal I}s_j`
            : m.router === "softmax"
              ? String.raw`w_i=\frac{e^{s_i}}{\sum_{j\in\mathcal I}e^{s_j}}`
              : undefined,
        )
        hidden = add(
          "dispatch",
          "Dispatch",
          width,
          { h: latent ? add("latent-in", "Latent down", width, { h }, undefined, "z=P_d h") : h, indices },
          undefined,
          latent ? "h_i=z" : String.raw`h_i=h,\quad i\in\mathcal I`,
        )
      }
      const gate = add("gate", "Gate projection", k, { h: hidden })
      const a = add(
        "activation",
        m.kimi ? "SiTU" : m.swigluOai ? "SwiGLU-OAI gate" : limit ? "Clamped SiLU" : "SiLU",
        k,
        { gate },
        undefined,
        m.kimi
          ? `a=${m.kimi.beta}\\tanh(g/${m.kimi.beta})\\sigma(g)`
          : m.swigluOai
            ? `a=g'\\sigma(${m.swigluOai.alpha}g'),\\ g'=\\min(g,${m.swigluOai.limit})`
            : limit
              ? String.raw`a=\operatorname{SiLU}(\min(g,${limit}))`
              : undefined,
      )
      const up = add(
        "up",
        m.kimi ? "Bounded up" : m.swigluOai ? "Shifted up" : limit ? "Clamped up" : "Up projection",
        k,
        { h: hidden },
        undefined,
        m.kimi
          ? `u=${m.kimi.upBeta}\\tanh(W_u h/${m.kimi.upBeta})`
          : m.swigluOai
            ? `u=1+\\operatorname{clip}(W_u h,-${m.swigluOai.limit},${m.swigluOai.limit})`
            : limit
              ? String.raw`u=\operatorname{clip}(W_u h,-${limit},${limit})`
              : undefined,
      )
      const down = add("down", "Down projection", width, {
        x: add(
          "mul",
          "Multiply",
          k,
          { a, up },
          undefined,
          limit || m.swigluOai || m.kimi ? "y=a\\odot u" : undefined,
        ),
      })
      let result = down
      if (weights) {
        const group: RepeatGroup = {
          label: "Routed expert",
          count: l.top,
          members: ["gate", "activation", "up", "mul", "down"],
          output: "down",
        }
        for (const op of ops) if (group.members.includes(op.id)) op.repeat = group
        const expert = { ...down, shape: logicalShape(ops.find((op) => op.id === group.output)!) }
        const routed = add(
          "aggregate",
          "Weighted sum",
          width,
          { weights, expert },
          undefined,
          String.raw`y=\sum_{i\in\mathcal I}w_i E_i(h)`,
        )
        if (l.shared)
          result = add("sum", "Add", d, {
            routed: latent
              ? add(
                  "latent-out",
                  "Latent up",
                  d,
                  { x: m.kimi ? add("latent-norm", "RMSNorm", width, { routed }) : routed },
                  undefined,
                  "y_{\\rm routed}=P_u x",
                )
              : routed,
            shared: add(
              "shared",
              m.kimi
                ? `Shared experts (${l.shared})`
                : gatedShared(m)
                  ? "Gated shared expert"
                  : "Shared expert",
              d,
              { h },
            ),
          })
      }
      if (m.hy4?.flash) add("post-norm", "RMSNorm", d, { result })
      break
    }
    case "csa": {
      if (m.hy4) {
        gatedMLAGraph(m, l, add)
        break
      }
      if (m.flash) {
        flashAttention(m, l, phase, add)
        break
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
          m.kimi ? "Channel Delta" : "Gated Delta",
          v,
          {
            conv,
            state: add("state", "Previous state", `${g.values} \\times ${g.kWidth} \\times ${g.vWidth}`),
            gates: add(
              "gates",
              "Decay + beta",
              m.kimi ? `${g.values} \\times (${g.kWidth}+1)` : String(g.values * 2),
              { h },
            ),
          },
          undefined,
          m.kimi ? step.formula : undefined,
        )
        add("out", "Output projection", d, {
          x: add("gate", "Norm + Gate", v, { delta, z: add("z", "Z projection", v, { h }) }),
        })
        break
      }
      const qr = m.qRank ? add("latent", "Q latent", String(m.qRank), { h }) : h
      const grouped = a === "GQA" || a === "MSA" || a === "QSA"
      const qShape = m.heads + " \\times " + m.width,
        kvShape = m.kvHeads + " \\times " + m.width
      const project = (name: "Q" | "K", shape: string) => {
        const projection = add(
          name + "proj",
          name + (m.qkvBias ? " projection + bias" : " projection"),
          shape,
          { h },
        )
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
        : m.kimi
          ? add("q-nope", "Q NoPE", qShape, { qr })
          : add("q", "Q + RoPE", qShape, { qr })
      const kv = grouped
        ? add("kv", "K RoPE", kvShape, { k: project("K", kvShape) })
        : add(
            "kv",
            m.kvRank ? "KV latent" : m.window ? "Window KV" : "Grouped KV",
            m.kvRank ? String(m.kvRank + (m.kimi?.extraKey ?? m.rope)) : m.kvHeads + " \\times " + m.width,
            { h },
          )
      const v = grouped ? add("v", m.qkvBias ? "V projection + bias" : "V projection", kvShape, { h }) : kv
      const read: Record<string, Port> = grouped ? { q, k: kv } : { q, kv }
      if (l.ratio) {
        const latent = add("compress", "Compress " + l.ratio, String(m.width), { h })
        read.cache = add("cache", "Rotated KV cache", "N \\times " + m.width, { latent })
      }
      if (a === "MSA" || a === "QSA") {
        const size = m.blockSize!,
          qsa = a === "QSA",
          blocks = qsa ? m.budget / size : m.budget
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
        const projected = add("index-key", m.kimi ? "Index K NoPE" : "Index keys", shape, { x: h })
        const layerNorm = m.kimi?.indexNorm === "layernorm"
        const key = m.kimi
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
      const out = m.linear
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
  }
  return ops
}

export const layoutKey = (ops: Op[]) =>
  ops
    .map(
      (op) =>
        op.id +
        ":" +
        Object.values(op.inputs)
          .map((i) => i.node)
          .join(","),
    )
    .join(";")
export const scope = (m: Model, l: Layer, s: Step) => [m.id, label(l), s.id].join("/")
