import type { Add, Port } from "../graph.ts"
import { isFFN, isRead, type Step } from "../steps.ts"
import { dimension, attnRes, residualPlan, usesOffsetNorm, type Model, type Layer } from "../model.ts"
import { identityGraph } from "./hunyuan.ts"
import { flashMath } from "./flash.ts"

function ffnSource(l: Layer, step: Step) {
  if (isFFN(step)) return "Attention pre-mix"
  return l.index ? (l.draft ? "DS" : "L") + (l.index - 1) + " FFN" : "Initial pre-mix"
}

export function residualGraph(m: Model, l: Layer, step: Step, h: Port, add: Add) {
  const plan = residualPlan(m)
  const d = String(m.dim)
  const part = isFFN(step) ? "FFN" : l.attention
  if (plan.kind === "iHC") {
    identityGraph(m, step, h, add)
    return
  }
  if (plan.kind === "AttnRes") {
    const { boundary, blocks: n } = attnRes(m, l, isFFN(step))
    if (isRead(step)) {
      if (!n) {
        add("norm", "RMSNorm", d, { x: h })
        return
      }
      const blocks = add("stored-blocks", "Stored blocks", n + " \\times " + d)
      const bank = add(
        "bank",
        "Block stack",
        n + 1 + " \\times " + d,
        { blocks, h },
        undefined,
        String.raw`B=[B_{\rm stored};h^\top]`,
      )
      const scores = add(
        "depth",
        "RMSNorm + score",
        String(n + 1),
        { bank },
        undefined,
        String.raw`s=\operatorname{RMSNorm}(B)w`,
      )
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
    return
  }
  if (plan.kind === "Gated residual") {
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
        String(plan.rank),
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
    return
  }
  if (isRead(step)) {
    let r = h
    if (plan.kind === "mHC") {
      const pre = plan.delayed
        ? add("pre", ffnSource(l, step), String(m.streams))
        : add(
            "pre",
            "Pre-mix",
            String(m.streams),
            { h },
            undefined,
            String.raw`\begin{gathered}z_p=W_p\operatorname{vec}(X)/\mathrm{rms}(X)\\p=\sigma(\alpha_p z_p+b_p)+\varepsilon\end{gathered}`,
          )
      r = add("reduce", "Weighted sum", d, { h, pre })
    }
    add("norm", "RMSNorm", d, { x: r }, undefined, usesOffsetNorm(m) ? step.formula : undefined)
  } else {
    const z = add("block", part + " output", d)
    let a = h,
      b = z
    if (plan.kind === "mHC") {
      const coeff = add(
        "coeff",
        "Mix projection",
        String(plan.coefficients),
        { h },
        undefined,
        String.raw`z=W\operatorname{vec}(X)/\mathrm{rms}(X)`,
      )
      const comb = add("comb", "Sinkhorn", `${m.streams} \\times ${m.streams}`, { coeff })
      a = add("mix", "Residual mix", dimension(m), { h, comb })
      b = add("post", "Post scaling", dimension(m), {
        z,
        weights: add(
          "weight",
          plan.delayed ? "Scaled sigmoid" : "Post",
          String(m.streams),
          { coeff },
          undefined,
          flashMath.weight,
        ),
      })
      if (plan.delayed) add("next", "Next pre-mix", String(m.streams), { coeff }, undefined, flashMath.next)
    }
    add("sum", "Add", dimension(m), { residual: a, update: b })
  }
}
