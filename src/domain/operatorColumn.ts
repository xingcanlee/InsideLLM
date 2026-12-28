import { initial, href } from "./navigation"
import { logicalShape } from "./mechanisms/operators"
import { graphFor } from "./graph"
import { stepsFor } from "./steps"
import type { Entry } from "./catalog"
import type { Comparison } from "./compareRoute"
import type { Column } from "./comparison"
export function operatorColumn(e: Entry, index: number, id: Comparison["step"]): Column {
  const { m } = e,
    l = m.layers[index]
  const step = stepsFor(m, l, "decode").find((s) => s.id === id)
  if (!step) return {}
  const ops = graphFor(m, l, step, "decode")
  const target = initial(m, l, "decode", id)
  const cells = ops.map((op) => {
    const inputs = Object.entries(op.inputs)
      .map(([k, v]) => k + " ← " + v.node)
      .join(" · ")
    const source = op.sourceLayer === undefined ? "" : "来自 L" + op.sourceLayer
    const repeated = op.repeat
      ? op.id === op.repeat.output
        ? "专家组输出"
        : "单专家 · 重复 " + op.repeat.count + " 次"
      : ""
    return [
      op.id,
      {
        text: op.name,
        shape: logicalShape(op),
        key: JSON.stringify([op.kind, op.name, op.outputs, op.inputs, op.sourceLayer, op.repeat?.count]),
        note: [source, repeated, inputs].filter(Boolean).join(" · "),
        href: href({ ...target, op: op.id }),
      },
    ]
  })
  return { "逻辑节点 · 输出与上游": Object.fromEntries(cells) }
}
