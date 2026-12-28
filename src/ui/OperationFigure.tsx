import { latentSymbols } from "../domain/mechanisms/ffn"
import { untrack } from "solid-js"
import { gatedShared, range } from "../domain/model"
import type { Op } from "../domain/graph"
import type { View } from "../controller"
import { Matrix, Wire, MathLabel, Add, Summation } from "./Glyphs"
import { TokenTable, AttentionMask } from "./DeepSeekPaths"
import { MixingMatrix } from "./MultiStream"
import { GroupProjection, Sigmoid } from "./FlashPath"
import { GateCurve, Weight, SignalBars, ScoreBars } from "./Projections"
import { expressions } from "../domain/mechanisms/formulas"
import { Value } from "./Formula"

// Center every operation on the same axis as its incoming and outgoing wires.
function Strip(p: { rows?: number; cols?: number; selected?: number; size?: number }) {
  const rows = p.rows ?? 1,
    cols = p.cols ?? 8,
    unit = p.size ?? 10
  return (
    <Matrix
      x={(-cols * unit) / 2}
      y={(-rows * unit) / 2}
      rows={rows}
      cols={cols}
      size={unit}
      fill={(r, c) => (r === p.selected ? "var(--accent)" : (r + c) % 3 ? "var(--pale)" : "var(--mark)")}
    />
  )
}
function Product(p: { indexed?: boolean; stream?: number }) {
  if (p.indexed)
    return (
      <>
        <MathLabel x={-58} y={0} tex="x_j" />
        <Wire d="M-39 0H-17" />
        <Add x={0} y={0} />
        <Wire d="M30 0H17" />
        <Add x={46} y={0} times />
        <MathLabel x={24} y={-29} width={32} tex="g_j" />
      </>
    )
  return (
    <>
      <MathLabel x={47} y={0} tex="z" />
      <Wire d="M32 0H17" />
      <Add x={0} y={0} times />
      <MathLabel x={0} y={-24} tex="q" />
      {range(4).map((i) => (
        <g>
          <path class="stream" d={`M-16 0Q-37 ${i * 13 - 19.5} -64 ${i * 13 - 19.5}`} />
          <rect
            x="-66"
            y={i * 13 - 24}
            width="9"
            height="9"
            fill={i === p.stream ? "var(--accent)" : "var(--pale)"}
          />
        </g>
      ))}
    </>
  )
}
function Combine(p: { count: number; weighted?: boolean }) {
  return (
    <>
      {range(p.count).map((i) => {
        const y = (i - (p.count - 1) / 2) * Math.min(14, 46 / Math.max(1, p.count - 1))
        return (
          <g>
            <path class="stream" d={`M-63 ${y}H-38 Q-16 ${y} -6 0`} />
            {p.weighted && <rect x="-47" y={y - 3} width="8" height="6" fill="var(--accent)" />}
          </g>
        )
      })}
      <Summation x={5} y={0} />
      <path class="wire" d="M22 0H57" />
    </>
  )
}
function Segments(p: { parts: number }) {
  return (
    <Matrix
      x={-37}
      y={-p.parts * 8}
      rows={p.parts * 2}
      cols={9}
      size={8}
      fill={(r) => ["var(--accent)", "var(--pale)", "var(--mark)"][Math.floor(r / 2) % 3]}
    />
  )
}
function Projection(p: { label: string; rows?: number; cols?: number }) {
  return <Weight labelSide x={-21} y={0} rows={p.rows ?? 4} cols={p.cols ?? 7} size={6} label={p.label} />
}

function Calculation(p: View & { op: Op }) {
  const { id, inputs } = p.op,
    { m, l } = p.ctx,
    step = untrack(p.c.step),
    j = () => p.c.route.stream
  const symbol = (tex: string) => <MathLabel x={0} y={0} tex={tex} />
  if (id === "ihc-pre" || id === "ihc-post" || (id === "weight" && m.hy4))
    return symbol(id === "ihc-pre" ? "p_i" : "q_j")
  if (id === "offset") return <MathLabel x={0} y={0} tex={p.c.route.mask ? "g_j+s_j" : "0"} />
  if (m.hy4 && step.part === "engram" && id === "gate") return <Sigmoid x={0} y={0} />
  if (id === "pool") return <Combine weighted count={m.hy4!.flash!.pool.size} />
  if (id === "expand") return <Segments parts={m.hy4!.flash!.pool.size} />
  if (id === "window") return <AttentionMask x={-31} y={-21} />
  if (id === "sum" && m.hy4 && step.part === "mhc") return symbol("x_j+q_j z")
  if (id === "update" && m.hy4) return symbol("x_j+u_j\\odot v")
  if (id === "x" || id.startsWith("tap"))
    return <Strip rows={m.streams} selected={m.streams > 1 ? j() : undefined} />
  if (id === "hc-down" || id === "hc-up" || id === "ple-key" || id === "ple-value")
    return (
      <Projection label={{ "hc-down": "W_d", "hc-up": "W_u", "ple-key": "W_k", "ple-value": "W_v" }[id]} />
    )
  if (m.gated && step.part === "mhc" && id === "reduce") return symbol("\\tfrac14\\sum_i g_i\\odot\\hat x_i")
  if (l.ple && step.part === "engram") {
    if (id === "hash") return symbol("h_2, h_3")
    if (id === "table") return <TokenTable x={-40} y={-20} rows={5} cols={10} size={8} selected={1} />
    if (id === "gate") return <Sigmoid x={0} y={0} />
    if (id === "ple-conv") return symbol(`\\operatorname{Conv}_{k=${m.gated!.kernel}}`)
    if (id === "update") return <Add x={0} y={0} />
    return <Strip rows={m.streams} />
  }
  if (id === "accept") return <Sigmoid x={0} y={0} />
  if (id === "channel") return symbol("w_q\\odot w_k")
  if (id === "wo-a") return <GroupProjection x={0} y={0} groups={m.spec.outputGroups!} />
  if (id === "inverse") return symbol("R^{-1}O")
  if (id === "sink") return <Strip rows={1} cols={12} size={7} />
  if (id === "index-weights") return <Projection label="W_w" />
  if (id === "index-q") return <Projection label="W_{I,q}" />
  if (id === "wk") return <Projection label="W_k" />
  if (id === "visible") return <Segments parts={2} />
  if (id === "context") return <TokenTable x={-40} y={-20} rows={5} cols={10} size={8} selected={3} />
  if (id === "out" && step.outputProjection) return <Projection label="W_{o,b}" />
  if (id === "softmax" && (inputs.sink || m.modelType === "deepseek_v4"))
    return symbol("\\operatorname{softmax}(s,b)")
  if (id === "weight" && (m.flash || m.modelType === "deepseek_v4")) return symbol("2\\sigma(z)")
  if (id === "block") return <SignalBars x={-27} y={4} scale={0.86} />
  if (id === "coeff")
    return (
      <>
        <g transform="translate(-54 0) scale(.55)">
          <SignalBars x={-30} y={2} normalized />
        </g>
        <Wire d="M-32 0H-10" />
        <g transform="translate(32 0)">
          <Projection label={"W_{\\rm mix}"} rows={5} cols={6} />
        </g>
      </>
    )
  if (id === "comb")
    return (
      <>
        <MathLabel x={-36} y={0} tex="A" />
        <Wire d="M-18 0H5" />
        <g transform="translate(36 0) scale(.92)">
          <MixingMatrix stream={j()} />
        </g>
      </>
    )
  if (id === "weight" || id === "next")
    return (
      <>
        <MathLabel x={-33} y={0} tex={id === "next" ? "p'" : "q"} />
        <g transform="translate(14 0)">
          <Strip cols={4} size={12} />
        </g>
      </>
    )
  if (id === "mix")
    return (
      <>
        <g transform="translate(-37 0)">
          <MixingMatrix stream={j()} />
        </g>
        <MathLabel x={36} y={0} tex={`\\sum_i C_{i${j()}}x_i`} />
      </>
    )
  if (id === "post") return <Product stream={j()} />
  if (id === "sum" && step.part === "mhc" && m.streams > 1)
    return (
      <>
        <MathLabel x={-46} y={0} tex={`r_${j()}`} />
        <Wire d="M-30 0H-16" />
        <Add x={0} y={0} />
        <Wire d="M31 0H16" />
        <MathLabel x={49} y={0} tex={`q_${j()} z`} />
        <MathLabel x={0} y={-26} tex={`y_${j()}`} />
      </>
    )
  if (step.part === "engram") {
    if (id === "hash")
      return (
        <>
          {range(m.memory!.max - 1).map((i) => (
            <g transform={`translate(0 ${(i - 1) * 18})`}>
              <MathLabel x={-40} y={0} tex={String(i + 2)} />
              <g transform="translate(14 0)">
                <Strip cols={m.memory!.heads} size={9} />
              </g>
            </g>
          ))}
        </>
      )
    if (id === "key") return <Strip rows={m.streams} selected={j()} />
    if (id === "kv") return <Projection label="W_{kv}" cols={9} rows={4} />
    if (id === "flat") return <Strip cols={15} size={8} />
    if (id === "value") return <Strip />
    if (id === "mask") return <MathLabel x={0} y={0} tex={p.c.route.mask ? "m=1" : "m=0"} />
    if (id === "gate") return <MathLabel x={0} y={0} tex={p.c.route.mask ? "g_j=\\sigma(s'_j)" : "g_j=0"} />
    if (id === "update") return <Product indexed />
    if (id === "sqrt") return <g transform="scale(.86)">{symbol(expressions.sqrt)}</g>
  }
  if (id === "dispatch")
    return (
      <g stroke="currentColor" fill="none" stroke-width="1.6">
        <path d="M-38 0H-20 Q-6 0 5 -16H33 M-20 0H33 M-20 0Q-6 0 5 16H33" />
        {[-16, 0, 16].map((y) => (
          <rect x="28" y={y - 4} width="10" height="8" fill="var(--pale)" />
        ))}
      </g>
    )
  if (id === "aggregate") return <Combine weighted count={l.top} />
  if (id === "collapse" || id.startsWith("mean"))
    return <Combine weighted={id === "collapse"} count={m.streams} />
  if (id === "weights")
    return (
      <>
        <MathLabel x={-34} y={0} tex="w_e" />
        <g transform="translate(19 0)">
          <Strip cols={l.top} size={Math.min(11, 70 / l.top)} />
        </g>
      </>
    )
  if (id === "activation")
    return (
      <>
        <path class="wire" d="M-42 10H42M0 20V-28" />
        <g transform="translate(0 10)">
          <GateCurve {...p} />
        </g>
      </>
    )
  if (id === "cat" || id === "concat") return <Segments parts={Object.keys(inputs).length} />
  if (id === "confidence") return symbol("W_c[h\\,;\\,e]")
  if (id === "sample")
    return (
      <g transform="translate(-53 0)">
        {range(m.spark!.block).map((i) => (
          <rect
            x={i * 22}
            y="-13"
            width="19"
            height="26"
            fill={i === p.c.route.slot ? "var(--accent)" : "var(--pale)"}
          />
        ))}
      </g>
    )
  if (id === "main" && !inputs.x) return symbol("x_{\\rm main}")
  if (id === "cache") return <TokenTable x={-40} y={-24} rows={6} cols={10} size={8} selected={3} />
  if (id === "kv" && m.window && !m.hy4)
    return <AttentionMask x={-31} y={-21} draft={l.draft && p.ctx.phase === "decode"} />
  if (id === "topk" || id === "blocks" || id === "candidates") return <AttentionMask x={-31} y={-21} sparse />
  if (id === "index-key" || (id === "kv" && m.kvRank > 0)) return <Strip rows={4} />
  if (id === "banks" || id === "bank") return <Segments parts={2} />
  if (id === "saved") return <AttentionMask x={-31} y={-21} sparse />
  if (id === "pass-window") return <AttentionMask x={-31} y={-21} />
  if (id === "pass-values") return symbol(expressions.reduce)
  if (id === "gates" && l.attention === "KDA") return symbol("\\alpha_{t,d},\\,\\beta_t")
  if (id === "delta" && l.attention === "KDA") return symbol("q_t^\\top S_t")
  if (id === "attn-score" || id === "pass-score")
    return (
      <Matrix
        x={-34}
        y={-24}
        rows={7}
        cols={10}
        size={7}
        fill={(r, c) =>
          c > r + 3 ? "var(--color-matrix-empty)" : (r + c) % 3 ? "var(--pale)" : "var(--mark)"
        }
      />
    )
  if (id === "softmax" || id === "joint") return symbol("\\operatorname{softmax}(s)")
  if (id === "compress" && l.ratio > 1)
    return (
      <>
        <g transform="translate(-33 0)">
          <Strip rows={4} cols={6} size={9} />
        </g>
        <Wire d="M-1 0H20" />
        <g transform="translate(44 0)">
          <Strip rows={2} cols={4} />
        </g>
      </>
    )
  const projection: Record<string, string> = {
    latent: "q,a",
    qproj: "q,b",
    kvproj: "kv",
    gate: "g",
    up: "u",
    down: "d",
    out: "O",
    bias: "b",
    logits: "lm",
    Qproj: "Q",
    Kproj: "K",
    v: "V",
    z: "z",
    compress: "kv",
    proj: step.id === "taps" ? "m" : "QKV",
  }
  if (projection[id] && !(id === "gate" && inputs.delta))
    return (
      <Projection label={`W_{${projection[id]}}`} rows={id === "down" ? 5 : 4} cols={id === "down" ? 5 : 8} />
    )
  if (id === "sum" || id === "mul") return <Add x={0} y={0} times={id === "mul"} />
  if (id === "router" || id === "depth" || id === "index-score" || id === "top")
    return <ScoreBars x={-36} y={21} top={id === "top" ? l.top : undefined} scale={0.81} />
  if (id === "norm" && !Object.keys(inputs).length)
    return <SignalBars x={-25} y={2} normalized scale={0.84} />
  if (p.op.kind === "norm")
    return (
      <>
        <SignalBars x={-59} y={4} scale={0.66} />
        <Wire d="M-14 4H13" />
        <SignalBars x={17} y={4} normalized scale={0.7} />
      </>
    )
  if (id === "shared") return symbol(gatedShared(m) ? "\\sigma(g)S(h)" : "S(h)")
  if (id === "q-nope" || id === "pass-q") return <Projection label="W_Q" />
  if (id === "latent-in" || id === "latent-out" || id === "pass-out")
    return <Projection label={id === "pass-out" ? "W_O" : latentSymbols[id]} />
  if (id === "attnres") return <Combine weighted count={Number(inputs.probs.shape)} />
  if (id === "q" || id === "kv-rope" || id === "kv")
    return (
      <g>
        <path d="M-27 17H27M-18 21V-21" class="wire" />
        <Wire d="M-18 17L24 1" />
        <path d="M-18 17L4 -18M-4 11Q-5 6 -10 5" class="stream" />
      </g>
    )
  if (id === "gate" && inputs.delta) return symbol("\\operatorname{Norm}(y)\\odot g")
  if (id === "table" || id === "markov")
    return <TokenTable x={-40} y={-20} rows={5} cols={10} size={8} selected={2} />
  if (id === "token" || id === "prev") return symbol(id === "token" ? "t_i" : "t_{i-1}")
  if (expressions[id]) return symbol(expressions[id])
  return <Strip rows={3} />
}

export function OperationFigure(p: View & { op: Op }) {
  return (
    <>
      <g transform="translate(80 32)">
        <Calculation {...p} />
      </g>
      <text class="rowTitle" text-anchor="middle" x="80" y="77">
        {p.op.name}
      </text>
      <foreignObject x="0" y="79" width="160" height="23" pointer-events="none">
        <div class="rowShape">
          <Value text={p.op.outputs.out} />
        </div>
      </foreignObject>
    </>
  )
}
