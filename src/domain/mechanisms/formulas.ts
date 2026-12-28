import type { Op } from "../graph.ts"
export const expressions: Record<string, string> = {
  logits: "\\ell=W_{\\rm vocab}h",
  markov: "e=E[t_{i-1}]",
  bias: "b=W_b e",
  "ple-key": "K=W_k e",
  "ple-value": "v=W_v e",
  "gated-value": "v_i=g_i v",
  "ple-conv": "c_i=\\operatorname{SiLU}(\\operatorname{Conv}(\\hat v_i))",
  banks: "\\mathrm{KV}=[\\mathrm{KV}_{1};\\mathrm{KV}_{2,W}]",
  "pass-score": "s_{ij}=\\alpha (q_i^{(2)})^\\top k_j",
  "pass-out": "y^{(2)}=W_o x^{(2)}",
  up: "u=W_u h",
  down: "y=W_d x",
  out: "y=W_o x",
  latent: "r=W_{q,a}h",
  z: "z=W_z h",
  sink: "b\\in\\mathbb R^H",
  activation: "x\\,\\sigma(x)",
  sqrt: "\\operatorname{sgn}(s)\\sqrt{\\max(|s|,c)}",
  "attn-score": "s_{ij}=\\alpha q_i^\\top k_j",
  reduce: "\\sum_j a_{ij}v_j",
  aggregate: "\\sum_e w_e E_e(h)",
  update: "x_j+g_j v",
  mix: "\\sum_i C_{ij}x_i",
  dot: "\\langle\\hat x_j\\odot w_j,\\hat k_j\\rangle /\\sqrt d",
  concat: "[h\\,;\\,e]",
  cat: "[h_1\\,;\\ldots;\\,h_n]",
  collapse: "\\sum_i p_i x_i",
  conv: "\\sum_{k\\ge0}w_k x_{t-k}",
  "output-gate": "y\\odot\\sigma(g)",
  sample: "t\\sim P",
  softmax: "a_i=\\operatorname{softmax}(s)_i",
}
export function nodeFormula(op: Op, multi: boolean) {
  if (op.formula) return op.formula
  const { id, inputs } = op
  if (op.kind === "norm" && !["weights", "softmax", "comb"].includes(id) && Object.keys(inputs).length) {
    const x = inputs.x?.node === "reduce" && multi ? "z" : "x"
    return `h=\\gamma\\odot ${x}/\\sqrt{\\tfrac1d\\sum_j ${x}_j^2+\\varepsilon}`
  }
  if (id === "reduce" && inputs.pre) return "z=\\sum_{i=0}^{3}p_i x_i"
  if (id === "top" || (id === "topk" && inputs.score)) return "\\mathcal I=\\operatorname{TopK}(s)"
  if (id === "gate" && inputs.h) return "g=W_g h"
  if (id === "proj" && inputs.x) return "y=W x"
  if (id === "proj" && inputs.h) return "[Q;K;V]=W_{qkv}h"
  if (id === "q" && inputs.q) return "Q'=\\operatorname{RoPE}(Q)"
  if (id === "kv" && inputs.k) return "K'=\\operatorname{RoPE}(K)"
  if (id === "kv" && inputs.flat) return "[K;V]=W_{kv}x"
  if (id === "table" && inputs.ids) return "e_j=E_j[\\mathrm{id}_j]"
  if (id === "table" && inputs.token) return "\\mathcal I=T[\\mathrm{token}]"
  if (id === "gate" && inputs.mask) return "g_j=m\\,\\sigma(s'_j)"
  if (id === "sum")
    return inputs.bias
      ? "\\ell+b"
      : inputs.routed
        ? "y_{\\rm routed}+y_{\\rm shared}"
        : multi
          ? "y_j=\\sum_i C_{ij}x_i+q_j z"
          : "y=x+z"
  if (id === "mul") return "\\operatorname{SiLU}(g)\\odot u"
  if (id.startsWith("mean")) return "\\tfrac14\\sum_i x_i"
  if (id === "comb") return "C=\\operatorname{Sinkhorn}(A)"
  if (id === "post") return "u_j=q_j z"

  if (id === "topk" && op.sourceLayer !== undefined) return `\\mathcal I=\\mathcal I_{${op.sourceLayer}}`
  if (id === "cache" && op.sourceLayer !== undefined) return `\\mathrm{KV}=\\mathrm{KV}_{${op.sourceLayer}}`
  if (id === "candidates" && op.sourceLayer !== undefined)
    return `\\mathcal B=\\mathcal B_{${op.sourceLayer}}`
  if (id === "index-key" && op.sourceLayer !== undefined) return `K_I=K_I^{(L_{${op.sourceLayer}})}`
  return expressions[id]
}

export function maskedMemoryFormula(hasOffset: boolean) {
  return (hasOffset ? "m" : "g_j") + "=0\\implies x'_j=x_j"
}
