import { dimension, label, type Model, type Layer, type Phase } from "./model.ts"
import { isFFN, isRead, type Step } from "./steps.ts"

export type Port = { node: string; port: string; shape: string }
export type Op = {
  id: string
  name: string
  inputs: Record<string, Port>
  outputs: Record<string, string>
  sourceLayer?: number
}
export type Layout = { width: number; height: number; nodes: [number, number][]; lines: string[] }
export const size = { width: 166, height: 54 }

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
      if (!ref.shape || seen.get(ref.node)?.outputs[ref.port] !== ref.shape)
        throw Error("Invalid upstream port or shape " + op.id + "." + name)
    }
    seen.set(op.id, op)
  }
}

export function graphFor(m: Model, l: Layer, step: Step, phase: Phase) {
  const ops: Op[] = []
  function add(
    id: string,
    name: string,
    shape: string,
    inputs: Op["inputs"] = {},
    sourceLayer?: number,
  ): Port {
    ops.push({ id, name, inputs, outputs: { out: shape }, sourceLayer })
    return { node: id, port: "out", shape }
  }
  const x = () => add("x", "输入", dimension(m))
  const d = String(m.dim),
    raw = () => add("norm", "RMSNorm 输出", d)
  const s = m.spark
  switch (step.part) {
    case "draft": {
      if (step.id === "taps") {
        const inputs = s!.targets.map((i) =>
          add("mean" + i, "L" + i + " · 流均值", d, {
            x: add("tap" + i, "L" + i + " · 输入", dimension(m), {}, i),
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
        const h = add("collapse", "最终读出", d, { x: x() })
        const logits = add("logits", "LM head", "vocab", { h: add("norm", "RMSNorm", d, { h }) })
        const e = add("markov", "Markov embed", String(s!.rank), { id: add("prev", "上一 Token", "1") })
        const bias = add("bias", "Markov head", "vocab", { e })
        add("sample", "Sample", "1", { logits: add("sum", "Logits + bias", "vocab", { logits, bias }) })
        add("confidence", "Confidence", "1", {
          x: add("concat", "Concat", String(m.dim + s!.rank), { h, e }),
        })
      }
      break
    }
    case "engram": {
      const h = x(),
        mem = m.memory!,
        n = mem.heads * (mem.max - 1)
      const ids = add("hash", "N-gram hash", String(n))
      const lookup = add("table", "Embedding", n + " × " + mem.width, { ids })
      const flat = add("flat", "Flatten", String(n * mem.width), { lookup })
      const kv = add("kv", "Wkv", String(5 * m.dim), { flat })
      const key = add("key", "Split K", dimension(m), { kv })
      const v = add("value", "Shared V", d, { kv })
      const score = add("dot", "归一化点积", "4", { h, key })
      const gate = add("gate", "σ · mask", "4", {
        x: add("sqrt", "Signed sqrt", "4", { score }),
        mask: add("mask", "Token mask", "1"),
      })
      add("update", "残差注入", dimension(m), { h, gate, v })
      break
    }
    case "mhc": {
      const h = x(),
        part = isFFN(step) ? "FFN" : l.attention
      if (isRead(step)) {
        let r = h
        if (m.streams > 1) {
          const pre = m.id === "dsv41" ? add("pre", step.sub, "4") : add("pre", "本层 pre", "4", { h })
          r = add("reduce", "Weighted sum", d, { h, pre })
        }
        add("norm", "RMSNorm", d, { x: r })
      } else {
        const z = add("block", part + " 输出", d)
        let a = h,
          b = z
        if (m.streams > 1) {
          const coeff = add("coeff", "Mix projection", "24", { h })
          const comb = add("comb", "Sinkhorn", "4 × 4", { coeff })
          a = add("mix", "残差混合", dimension(m), { h, comb })
          b = add("post", "Post × z", dimension(m), { z, weights: add("weight", "Post", "4", { coeff }) })
          if (m.id === "dsv41") add("next", "下一子层 pre", "4", { coeff })
        }
        add("sum", "Add", dimension(m), { residual: a, update: b })
      }
      break
    }
    case "moe": {
      const h = raw(),
        k = String(l.intermediate)
      let route: Record<string, Port> = {}
      if (l.experts) {
        const scores = add("router", "Router", String(l.experts), { h })
        const indices = l.hash
          ? add("table", "Token → Expert", String(l.top), { token: add("token", "Token ID", "1") })
          : add("top", "Select Top-K", String(l.top), { scores })
        route = { indices, weights: add("weights", "Normalize & scale", String(l.top), { scores, indices }) }
      }
      const gate = add("gate", "Gate projection", k, { h })
      const a = add("activation", "SiLU", k, { gate })
      const up = add("up", "Up projection", k, { h })
      const down = add("down", "Down projection", d, { x: add("mul", "Multiply", k, { a, up }) })
      if (l.experts) {
        const routed = add("aggregate", "专家加权 × " + l.top, d, { ...route, expert: down })
        if (l.shared)
          add("sum", "Add", d, {
            routed,
            shared: add("shared", m.linear ? "门控共享专家" : "共享专家", d, { h }),
          })
      }
      break
    }
    case "csa": {
      const a = l.attention
      const main = l.draft ? add("main", "主干投影", d) : null
      if (main && phase === "prefill") {
        add("cache", "写入窗口 KV", m.window + " × " + m.width, {
          kv: add("kv", "KV + RoPE", String(m.width), { main }),
        })
        break
      }
      const h = raw()
      if (a === "GDN") {
        const g = m.linear!
        const v = String(g.values * g.vWidth)
        const qkv = add("proj", "QKV", String(g.keys * g.kWidth * 2 + g.values * g.vWidth), { h })
        const conv = add("conv", "Causal Conv1d", qkv.shape, { qkv })
        const delta = add("delta", "Gated Delta", v, {
          conv,
          state: add("state", "上一步状态", `${g.values} × ${g.kWidth} × ${g.vWidth}`),
          gates: add("gates", "Decay / β", String(g.values * 2), { h }),
        })
        add("out", "Output projection", d, {
          x: add("gate", "Norm + Gate", v, { delta, z: add("z", "Z projection", v, { h }) }),
        })
        break
      }
      const qr = m.qRank ? add("latent", "Q latent", String(m.qRank), { h }) : h
      const q = add("q", "Q + RoPE", m.heads + " × " + m.width, { qr })
      const kv = add(
        "kv",
        a === "DSA" ? "KV latent" : m.window ? "Window KV" : "Grouped K / V",
        a === "DSA" ? String(m.kvRank + m.rope) : m.kvHeads + " × " + m.width,
        { h, ...(main ? { main } : {}) },
      )
      const read: Record<string, Port> = { q, kv }
      let latent: Port | undefined
      if (l.ratio) {
        if (l.kv === l.index) {
          latent = add(
            "compress",
            l.ratio === 1 ? "KV projection" : "Compress × " + l.ratio,
            String(m.width),
            { h },
          )
          read.cache = add("cache", "RoPE · KV cache", "N × " + m.width, { latent })
        } else read.cache = add("cache", "KV · L" + l.kv, "N × " + m.width, {}, l.kv!)
      }
      if (l.selection !== null || a === "DSA") {
        if (l.selection === l.index || a === "DSA") {
          const inputs: Record<string, Port> = { qr }
          if (l.candidates !== null) {
            inputs.candidates = add(
              "candidates",
              "候选块 · L" + l.candidates,
              "≤ " + m.candidate!.blocks,
              {},
              l.candidates,
            )
            inputs.key = add("index-key", "索引键 · L" + l.kv, "N × " + m.indexWidth, {}, l.kv!)
          } else
            inputs.key = add("index-key", "索引键", "N × " + m.indexWidth, {
              x: a === "CSA" ? h : (latent ?? h),
            })
          const score = add("index-score", "Indexer score", "N", { ...inputs })
          read.indices = add("topk", "Top-K", "≤ " + m.budget, { score })
          if (m.candidate?.source === l.index && !l.draft)
            add("blocks", "发布候选块", "≤ " + m.candidate.blocks, { score })
        } else read.indices = add("topk", "Top-K · L" + l.selection, "≤ " + m.budget, {}, l.selection!)
      }
      const score = add("attn-score", "Attention score", "H × K", read)
      const prob = add("softmax", "Softmax", "H × K", { score })
      const weighted = add("reduce", "Weighted values", m.heads + " × " + (m.vHead || m.width), {
        prob,
        kv,
        ...(read.cache ? { cache: read.cache } : {}),
      })
      const out = m.linear
        ? add("output-gate", "Output gate", weighted.shape, {
            weighted,
            gate: add("gate", "Gate projection", weighted.shape, { h }),
          })
        : weighted
      add("out", "Output projection", d, { out })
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
