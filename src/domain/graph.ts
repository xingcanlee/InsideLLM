import { residualGraph } from "./mechanisms/residual-graph.ts"
import { ffnGraph } from "./mechanisms/ffn-graph.ts"
import { attentionGraph } from "./mechanisms/attention-graph.ts"
import { classify, logicalShape, type OperatorKind, type RepeatGroup } from "./mechanisms/operators.ts"
import { flashMath } from "./mechanisms/flash.ts"
import { dimension, label, type Model, type Layer, type Phase } from "./model.ts"
import type { Step } from "./steps.ts"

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
      const hash = (count: number) =>
        add(
          "hash",
          "N-gram hash",
          String(count),
          {},
          undefined,
          String.raw`i_{n,j}=H_{n,j}(t_{p-n+1},\ldots,t_p)`,
        )
      if (l.ple && m.gated) {
        const g = m.gated,
          h = x()
        const ids = hash((g.max - 1) * g.heads)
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
      const ids = hash(n)
      const lookup = add("table", "Embedding", n + " \\times " + mem.width, { ids })
      const flat = add(
        "flat",
        m.hy4 ? "Lookup RMSNorm" : "Flatten",
        String(n * mem.width),
        { lookup },
        undefined,
        m.hy4
          ? String.raw`x=\operatorname{RMSNorm}(\operatorname{vec}(E))`
          : String.raw`x=\operatorname{vec}(E)`,
      )
      const kv = add("kv", "Wkv", String(5 * m.dim), { flat })
      const key = add(
        "key",
        "Split K",
        dimension(m),
        { kv },
        undefined,
        String.raw`K=\operatorname{Split}_{K}([K;V])`,
      )
      const v = add(
        "value",
        m.hy4 ? "V RMSNorm" : "Shared V",
        d,
        { kv },
        undefined,
        m.hy4 ? "v=\\operatorname{RMSNorm}(V)" : String.raw`v=\operatorname{Split}_{V}([K;V])`,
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
      residualGraph(m, l, step, x(), add)
      break
    }
    case "moe": {
      ffnGraph(m, l, raw(), add, ops)
      break
    }
    case "csa": {
      attentionGraph(m, l, step, phase, raw, add)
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
