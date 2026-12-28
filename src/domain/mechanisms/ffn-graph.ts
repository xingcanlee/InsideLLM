import type { Add, Op, Port } from "../graph.ts"
import type { Model, Layer } from "../model.ts"
import { activationGate, ffnPlan, latentSymbols } from "./ffn.ts"
import { flashMath } from "./flash.ts"
import { logicalShape, type RepeatGroup } from "./operators.ts"

export function ffnGraph(m: Model, l: Layer, h: Port, add: Add, ops: Op[]) {
  const plan = ffnPlan(m, l)
  const latent = plan.kind === "latent"
  const activation = activationGate(m, l)
  const d = String(m.dim),
    width = String(plan.width),
    k = String(l.intermediate)
  let weights: Port | undefined,
    hidden = h
  if (l.experts) {
    const biased = m.router === "sigmoid" || m.router === "sqrtsoftplus"
    const groups = m.routerGroups
    const scores = add(
      "router",
      m.router === "sqrtsoftplus" ? "Sqrt-Softplus" : m.router === "sigmoid" ? "Sigmoid router" : "Router",
      String(l.experts),
      { h },
      undefined,
      m.router === "sqrtsoftplus"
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
          groups ? "Group + Top-K" : biased ? "Biased Top-K" : "Select Top-K",
          String(l.top),
          { scores },
          undefined,
          groups
            ? String.raw`\begin{gathered}u=s+b,\quad a_g=\sum_{i\in\operatorname{Top2}(u_g)}u_i\\G=\operatorname{TopK}_{${groups.keep}}(a)\\\mathcal I=\operatorname{TopK}_{${l.top}}(u|_G)\end{gathered}`
            : biased
              ? flashMath.select
              : undefined,
        )
    weights = add(
      "weights",
      "Normalize & scale",
      String(l.top),
      { scores, indices },
      undefined,
      biased
        ? String.raw`w_i=${m.scale}s_i/\sum_{j\in\mathcal I}s_j`
        : m.router === "softmax"
          ? String.raw`w_i=\frac{e^{s_i}}{\sum_{j\in\mathcal I}e^{s_j}}`
          : undefined,
    )
    hidden = add(
      "dispatch",
      "Dispatch",
      width,
      {
        h: latent
          ? add("latent-in", "Latent down", width, { h }, undefined, `z=${latentSymbols["latent-in"]} h`)
          : h,
        indices,
      },
      undefined,
      latent ? "h_i=z" : String.raw`h_i=h,\quad i\in\mathcal I`,
    )
  }
  const gate = add("gate", "Gate projection", k, { h: hidden })
  const a = add("activation", activation.label, k, { gate }, undefined, activation.formula)
  const up = add("up", activation.up, k, { h: hidden }, undefined, activation.upFormula)
  const down = add("down", "Down projection", width, {
    x: add("mul", "Multiply", k, { a, up }, undefined, activation.formula ? "y=a\\odot u" : undefined),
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
      String.raw`y=\sum_{i\in\mathcal I}w_i E_i(${latent ? "z" : "h"})`,
    )
    result = latent
      ? add(
          "latent-out",
          "Latent up",
          d,
          { x: plan.preUpNorm ? add("latent-norm", "RMSNorm", width, { routed }) : routed },
          undefined,
          `y_{\\rm routed}=${latentSymbols["latent-out"]} x`,
        )
      : routed
    if (l.shared)
      result = add("sum", "Add", d, {
        routed: result,
        shared: add(
          "shared",
          plan.gatedShared
            ? "Gated shared expert"
            : l.shared > 1
              ? `Shared experts (${l.shared})`
              : "Shared expert",
          d,
          { h },
          undefined,
          plan.gatedShared
            ? String.raw`y_s=\sigma(g(h))\,S(h)`
            : l.shared > 1
              ? String.raw`y_s=\sum_{i=1}^{${l.shared}} S_i(h)`
              : String.raw`y_s=W_d^{s}\big(a_s(h)\odot u_s(h)\big)`,
        ),
      })
  }
  if (plan.postNorm) add("post-norm", "RMSNorm", d, { result })
}
