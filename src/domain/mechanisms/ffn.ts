import type { Rows, Step } from "../steps.ts"
import { denseName, expertWidth, gatedShared, inLoop, moeName, type Layer, type Model } from "../model.ts"

// The outer projection pair is shared by all selected experts, outside dispatch.
export const latentSymbols = { "latent-in": "P_d", "latent-out": "P_u" } as const

export function ffnPlan(m: Model, l: Layer) {
  const latent = l.experts ? m.ffn?.latent : undefined
  const limit = m.ffn?.expertLimit ?? (l.experts ? m.ffn?.routedLimit : undefined)
  const kind = !l.experts ? "dense" : latent ? "latent" : "routed"
  return {
    kind,
    width: expertWidth(m, l),
    preUpNorm: !!latent?.preUpNorm,
    postNorm: !!m.ffn?.postNorm,
    gatedShared: !!l.shared && gatedShared(m),
    limit,
    activation: m.swigluOai ? "SwiGLU-OAI" : denseName(m),
  } as const
}

// Formula, caption and illustrative curve all use the same gate parameters.
export function activationGate(m: Model, l: Layer) {
  const { limit } = ffnPlan(m, l)
  const situ = m.ffn?.situ
  if (situ) {
    const { beta, upBeta } = situ
    return {
      label: "SiTU",
      formula: `a=${beta}\\tanh(g/${beta})\\sigma(g)`,
      up: "Bounded up",
      upFormula: `u=${upBeta}\\tanh(W_u h/${upBeta})`,
      evaluate: (g: number) => (beta * Math.tanh(g / beta)) / (1 + Math.exp(-g)),
    }
  }
  if (m.swigluOai) {
    const { alpha, limit: clamp } = m.swigluOai
    return {
      label: "SwiGLU-OAI gate",
      formula: `a=g'\\sigma(${alpha}g'),\\ g'=\\min(g,${clamp})`,
      up: "Shifted up",
      upFormula: `u=1+\\operatorname{clip}(W_u h,-${clamp},${clamp})`,
      evaluate: (g: number) => {
        const x = Math.min(clamp, g)
        return x / (1 + Math.exp(-alpha * x))
      },
    }
  }
  return {
    label: limit ? "Clamped SiLU" : "SiLU",
    formula: limit ? String.raw`a=\operatorname{SiLU}(\min(g,${limit}))` : undefined,
    up: limit ? "Clamped up" : "Up projection",
    upFormula: limit ? String.raw`u=\operatorname{clip}(W_u h,-${limit},${limit})` : undefined,
    evaluate: (g: number) => {
      const x = limit ? Math.min(g, limit) : g
      return x / (1 + Math.exp(-x))
    },
  }
}

// Logical matrices only. No router, norm, biases, scale tensors or packing overhead.
export function ffnWeights(m: Model, l: Layer) {
  const { width, kind } = ffnPlan(m, l)
  const single = 3 * width * l.intermediate
  const shared = 3 * m.dim * l.intermediate * l.shared
  const pair = kind === "latent" ? 2 * m.dim * width : 0
  const fixed = shared + pair
  return {
    pair,
    total: single * (l.experts || 1) + fixed,
    active: single * (l.top || 1) + fixed,
  }
}

function ffnFormula(m: Model, l: Layer, plan: ReturnType<typeof ffnPlan>) {
  const situ = m.ffn?.situ
  const norm = (x: string) => `\\operatorname{RMSNorm}(${x})`
  let y: string
  if (plan.kind === "dense") {
    if (situ)
      return `${activationGate(m, l).formula},\\quad y=W_d(a\\odot ${situ.upBeta}\\tanh(u/${situ.upBeta}))`
    y = m.swigluOai
      ? `W_d(\\bar g\\sigma(${m.swigluOai.alpha}\\bar g)\\odot(1+\\bar u))`
      : plan.postNorm
        ? "\\operatorname{SwiGLU}(x)"
        : "W_d(\\operatorname{SiLU}(W_g x)\\odot W_u x)"
  } else {
    if (plan.kind === "latent") {
      const aggregate = `\\sum_i w_i E_i(${latentSymbols["latent-in"]} x)`
      y = latentSymbols["latent-out"] + (plan.preUpNorm ? norm(aggregate) : aggregate)
    } else y = "\\sum_{i\\in\\mathcal{I}}w_i E_i(x)"
    if (l.shared) y += plan.gatedShared ? "+\\sigma(g)S(x)" : "+S(x)"
  }
  return "y=" + (plan.postNorm ? norm(y) : y)
}

export function feedForward(m: Model, l: Layer): Step {
  const plan = ffnPlan(m, l)
  const { width: d, preUpNorm, postNorm } = plan
  const situ = m.ffn?.situ
  const k = l.intermediate,
    moe = l.experts > 0
  const rows: Rows = [
    ["Gate 投影", `${d} \\to ${k}`],
    ["Up 投影", `${d} \\to ${k}`],
    ["Down 投影", `${k} \\to ${d}`],
  ]
  if (m.swigluOai)
    rows.push(["SwiGLU-OAI 系数", String(m.swigluOai.alpha)], ["Clamp", String(m.swigluOai.limit)])
  if (m.router === "sqrtsoftplus")
    rows.push(["路由评分", "Sqrt-Softplus"], ["SwiGLU Clamp", String(plan.limit)])
  if (moe && m.routerGroups)
    rows.push(["保留组 / 总组数", `${m.routerGroups.keep} / ${m.routerGroups.count}`])
  if (m.ffn?.routedLimit && moe) rows.push(["路由专家 Clamp", String(plan.limit)])
  if (plan.kind === "latent") {
    rows.push(["路由降维", `${m.dim} \\to ${d}`], ["汇总后升维", `${d} \\to ${m.dim}`])
    if (l.shared) rows.push(["共享专家", `${l.shared} \\times ${m.dim}`])
    if (preUpNorm) rows.push(["升维前 RMSNorm", String(d)])
  }
  if (postNorm) rows.push(["输出 RMSNorm", String(m.dim)])
  if (moe) rows.unshift(["路由投影", `${m.dim} \\to ${l.experts}`], ["专家 ID / 权重", String(l.top)])
  const routing = l.hash
    ? "按 Token ID 查表选专家，使用路由分数计算对应权重。"
    : m.routerGroups
      ? `先按每组加偏置分数最高的两项之和保留 ${m.routerGroups.keep} 组，再从保留组中挑选专家。权重使用未加偏置的分数。`
      : m.router === "sigmoid"
        ? "Sigmoid 打分后加路由偏置选取专家，使用未加偏置的入选分数归一化。"
        : m.router === "softmax"
          ? `路由器选出得分最高的 ${l.top} 个专家，归一化权重后汇总输出。`
          : "路由偏置参与选取。用原始分数归一化并缩放，再加权汇总专家输出。"
  return {
    id: "ffn",
    part: "moe",
    name: moe ? moeName(m) : denseName(m),
    sub: moe ? `${l.top} routed${l.shared ? " + " + l.shared + " shared" : ""}` : `${d} \\to ${k} \\to ${d}`,
    rows,
    body: [
      inLoop(m, l) && "两轮共用专家权重，路由分别计算。",
      moe && routing,
      m.router === "sqrtsoftplus" &&
        `路由使用 Sqrt-Softplus 评分。Gate 上限 Clamp 为 ${plan.limit}，Up 对称 Clamp。`,
      m.ffn?.routedLimit && moe && `仅路由专家执行 Clamp，Gate 上限和 Up 对称 Clamp 均为 ${plan.limit}。`,
      situ && `SiTU-GLU 对 Gate 和 Up 分别以 ${situ.beta}、${situ.upBeta} 为尺度做 Tanh Clamp。`,
      m.swigluOai && "SwiGLU-OAI 对 Gate 做上限 Clamp，对 Up 做对称 Clamp 后加一。",
      plan.kind === "latent" &&
        `路由使用 ${m.dim} 维输入。路由专家在 ${d} 维 Latent 空间计算，加权汇总后${preUpNorm ? "经 RMSNorm " : ""}升维。`,
      l.shared > 0 &&
        (plan.gatedShared
          ? "另有一个门控共享专家。"
          : `${l.shared} 个全维度共享专家始终参与，与路由结果相加。`),
      !moe &&
        !situ &&
        !m.swigluOai &&
        "所有 Token 通过同一个前馈网络。Gate 分支经 SiLU 激活后与 Up 分支逐元素相乘，降回隐藏维度。",
      postNorm && "输出再经 RMSNorm。",
    ]
      .filter(Boolean)
      .join(""),
    formula: ffnFormula(m, l, plan),
    line: m.modelType === "deepseek_v4" ? "546-L645" : m.id === "dsv32" ? "646-L805" : "811-L905",
  }
}
