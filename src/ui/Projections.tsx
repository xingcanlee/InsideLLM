import { activationGate } from "../domain/mechanisms/ffn"
import type { JSX } from "@solidjs/web"
import { denseName, moeName, attnRes, range } from "../domain/model"
import type { View } from "../controller"
import { Wire, Matrix, Area, Add, MathLabel } from "./Glyphs"

// The same scale is used for all three FFN projections in a layer.
export function Weight(p: {
  x: number
  y: number
  rows: number
  cols: number
  label: string
  labelSide?: boolean
  size?: number
}) {
  const unit = p.size ?? 7
  const w = p.cols * unit,
    h = p.rows * unit
  return (
    <g transform={`translate(${p.x} ${p.y})`}>
      <rect
        x={-w / 2 - 1}
        y={-h / 2 - 1}
        width={w + 1}
        height={h + 1}
        stroke="var(--mark)"
        fill="var(--color-paper)"
      />
      <Matrix
        x={-w / 2}
        y={-h / 2}
        rows={p.rows}
        cols={p.cols}
        size={unit}
        fill={(i, j) => ((i + j) % 5 === 0 ? "var(--pale)" : "var(--wash)")}
      />
      <MathLabel x={p.labelSide ? w / 2 + 26 : 0} y={p.labelSide ? 0 : h / 2 + 19} tex={p.label} />
    </g>
  )
}

// Illustrative scores, with the same ranked selection in both views.
export function ScoreBars(p: { x: number; y: number; top?: number; scale?: number }) {
  const heights = range(15).map((j) => 10 + ((j * 37 + 3) % 43))
  const cutoff = [...heights].sort((a, b) => b - a)[(p.top ?? heights.length) - 1] ?? 0
  return (
    <g transform={`translate(${p.x} ${p.y}) scale(${p.scale ?? 1})`}>
      {heights.map((h, j) => (
        <rect x={6 * j} y={-h} width="4.5" height={h} fill={h >= cutoff ? "var(--accent)" : "var(--pale)"} />
      ))}
    </g>
  )
}

export function SignalBars(p: { x: number; y: number; normalized?: boolean; scale?: number }) {
  return (
    <g transform={`translate(${p.x} ${p.y}) scale(${p.scale ?? 1})`}>
      <path d="M-3 0H62" stroke="var(--color-wire)" stroke-width="1" />
      {[21, -10, 37, 13, -14, -27, 9, 25, -16, 8].map((a, j) => {
        const h = a * (p.normalized ? 0.63 : 1)
        return (
          <rect
            x={6 * j}
            width="4.5"
            y={Math.min(-h, 0)}
            height={Math.abs(h)}
            fill={h > 0 ? "var(--mark)" : "var(--pale)"}
          />
        )
      })}
    </g>
  )
}
function Normalize(p: View & { ffn: boolean }) {
  return (
    <Area {...p} id={p.ffn ? "mix" : "read"} x={88} y={68} w={178} h={155}>
      <text class="symbol" x="122" y="97">
        {attnRes(p.ctx.m, p.ctx.l, p.ffn).blocks > 0 ? "AttnRes" : "RMSNorm"}
      </text>
      <SignalBars x={99} y={144} />
      <SignalBars x={196} y={144} normalized />
      <Wire d="M165 144H189" />
      <MathLabel
        x={176}
        y={202}
        width={186}
        tex={
          attnRes(p.ctx.m, p.ctx.l, p.ffn).blocks > 0
            ? "\\operatorname{Norm}(B^\\top p)"
            : p.ctx.m.swigluOai
              ? "(1+\\gamma)\\odot x/\\mathrm{rms}(x)"
              : "\\gamma\\odot x/\\mathrm{rms}(x)"
        }
      />
    </Area>
  )
}

function GroupedAttention(p: View) {
  const { m } = p.ctx
  const n = m.heads / m.kvHeads
  return (
    <Area {...p} id="attn" x={287} y={43} w={690} h={196}>
      <rect x="288" y="44" width="688" height="194" class="field" />
      <text class="heading" x="307" y="70">
        GQA
      </text>
      <path class="wire" d="M288 144H323M323 90V198" />
      {["Q", "K", "V"].map((name, i) => {
        const y = 90 + i * 54
        return (
          <g>
            <Wire d={`M323 ${y}H353`} />
            <Weight x={380} y={y} cols={6} rows={i ? 1 : 3} size={7} label={`W_${name}`} />
            {i < 2 ? (
              <>
                {m.qkNorm === "none" ? (
                  <Wire d={`M405 ${y}H515`} />
                ) : (
                  <>
                    <Wire d={`M405 ${y}H420`} />
                    <text class="mid" x="464" y={y + 5}>
                      {m.qkNorm === "layer" ? "跨头 Norm" : "Norm"}
                    </text>
                    <Wire d={`M508 ${y}H521`} />
                  </>
                )}
                <text class="mid" x="549" y={y + 5}>
                  RoPE
                </text>
              </>
            ) : null}
            <Wire d={`M${i < 2 ? 580 : 405} ${y}H609`} />
            {range(i ? m.kvHeads : m.heads).map((j) => {
              const w = 136 / (i ? m.kvHeads : m.heads),
                group = i ? j : Math.floor(j / n)
              return (
                <rect
                  x={614 + j * w}
                  y={y - 10}
                  height={20}
                  width={w - Math.min(w * 0.24, 1.1)}
                  fill={
                    group === 0
                      ? "var(--color-mech-attn)"
                      : group % 2
                        ? "var(--color-mech-attn-pale)"
                        : "var(--color-mech-attn-mark)"
                  }
                />
              )
            })}
            <text class="caption" x="681" y={y + 28}>
              {i ? m.kvHeads : m.heads} {name}
            </text>
            <path d={`M754 ${y}C778 ${y} 765 ${120 + i * 24} 793 ${120 + i * 24}`} class="wire" />
          </g>
        )
      })}
      <Matrix
        x={793}
        y={109}
        rows={9}
        cols={9}
        size={8}
        fill={(r, c) => (c <= r ? "var(--mark)" : "var(--color-matrix-empty)")}
      />
      <text class="caption" x="828" y="203">
        Attention
      </text>
      <Wire d="M866 144H897" />
      <Weight x={923} y={144} cols={6} rows={6} label="W_O" />
      <path d="M946 144H976" class="wire" />
      {m.linear && (
        <text class="caption" x="919" y="84">
          Gate
        </text>
      )}
    </Area>
  )
}

function DenseFFN(p: View) {
  return (
    <Area {...p} id="ffn" x={287} y={43} w={690} h={196}>
      <rect x="288" y="44" width="688" height="194" class="field" />
      <text x="307" y="70" class="heading">
        {denseName(p.ctx.m)}
      </text>
      <DensePath {...p} />
    </Area>
  )
}
function denseSize({ m, l }: View["ctx"]) {
  return Math.round((5 * l.intermediate) / m.dim)
}
// The down projection grows vertically. Reserve its full matrix and math label.
export function denseViewBox(ctx: View["ctx"]) {
  const halfHeight = (denseSize(ctx) * 7) / 2
  const top = Math.min(46, Math.floor(143 - halfHeight - 6))
  const bottom = Math.max(246, Math.ceil(143 + halfHeight + 19 + 17 + 5))
  return `272 ${top} 718 ${bottom - top}`
}
export function GateCurve(p: View) {
  const gate = activationGate(p.ctx.m, p.ctx.l)
  return (
    <path
      d={`M${range(73)
        .map((i) => `${i - 36} ${-10 * gate.evaluate((i - 36) / 10)}`)
        .join("L")}`}
      stroke="var(--accent)"
      stroke-width="2.4"
      fill="none"
    />
  )
}

export function DensePath(p: View) {
  const { m, l } = p.ctx
  const k = denseSize(p.ctx)
  return (
    <>
      <path class="wire" d="M288 144H331M331 96V186" />
      {[96, 186].map((y, j) => (
        <g>
          <Wire d={`M331 ${y}H${449 - k * 3.5 - 5}`} />
          <Weight x={449} y={y} rows={5} cols={k} label={j ? "W_u" : "W_g"} />
          <Wire d={`M${449 + k * 3.5 + 3} ${y}H${j ? 685 : 553}`} />
        </g>
      ))}
      <path class="wire" d="M564 99H649M603 112V62" />
      <g transform="translate(603 99)">
        <GateCurve {...p} />
      </g>
      <text x="604" y="131" class="caption">
        {m.swigluOai ? "OAI gate" : activationGate(m, l).label}
      </text>
      <Wire d="M650 96H705V125" />
      {m.swigluOai && (
        <text class="caption" x="605" y="210">
          Clamp + 1
        </text>
      )}
      <Wire d="M686 186H705V160" />
      <Add x={705} y={143} times />
      <Wire d="M721 143H843" />
      <MathLabel x={783} y={119} tex={`\\mathbb{R}^{${l.intermediate}}`} />
      <Weight x={865} y={143} cols={5} rows={k} label="W_d" />
      <path class="wire" d="M886 143H976" />
    </>
  )
}

export function SingleStream(p: View & { otherAttention: () => JSX.Element; otherFFN: () => JSX.Element }) {
  const { m, l } = p.ctx
  return (
    <>
      <MathLabel x={89} y={20} tex={`x\\in\\mathbb R^{${m.dim}}`} />
      <Wire d="M51 39V137" />
      {[false, true].map((ffn, i) => (
        <g transform={`translate(0 ${i * 276})`}>
          {attnRes(m, l, ffn).boundary ? (
            <>
              <path d="M51 144V34H557" class="skip" marker-end="url(#arr)" />
              <text class="caption" x="608" y="38">
                存入块
              </text>
            </>
          ) : (
            <path d="M51 144V34H1034V127" class="skip" marker-end="url(#arr)" />
          )}
          <circle cx="51" cy="144" r="4" fill="var(--color-mech-mhc)" />
          <Wire d="M51 144H90" />
          <Normalize {...p} ffn={ffn} />
          <Wire d="M258 144H288" />
          {ffn ? (
            l.experts ? (
              <Area {...p} id="ffn" x={287} y={43} w={690} h={196}>
                <rect x="288" y="44" width="688" height="194" class="field" />
                <text x="307" y="70" class="heading">
                  {moeName(m)}
                </text>
                <path class="wire" d="M288 144H322M942 144H976" />
                <g transform="translate(322 70)">{p.otherFFN()}</g>
              </Area>
            ) : (
              <DenseFFN {...p} />
            )
          ) : l.attention === "MSA" ? (
            <Area {...p} id="attn" x={287} y={43} w={690} h={196}>
              <rect x="288" y="44" width="688" height="194" class="field" />
              <text x="307" y="70" class="heading">
                MSA
              </text>
              <path class="wire" d="M288 144H322M942 144H976" />
              <g transform="translate(322 70)">{p.otherAttention()}</g>
            </Area>
          ) : l.attention === "GQA" ? (
            <GroupedAttention {...p} />
          ) : (
            <g transform="translate(-69 72)">{p.otherAttention()}</g>
          )}
          {!ffn && l.attention !== "GQA" && l.attention !== "MSA" && (
            <path class="wire" d="M288 144H447M815 144H976" />
          )}
          <Area {...p} id={ffn ? "write" : "inject"} x={991} y={96} w={87} h={98}>
            <Wire d="M976 144H1016" />
            {attnRes(m, l, ffn).boundary ? (
              <path class="skip" d="M1016 144H1034V159" />
            ) : (
              <Add x={1034} y={144} />
            )}
          </Area>
        </g>
      ))}
      <path class="skip" d="M1034 159V262H51V310" />
      <Wire d="M600 262H521" />
      <Wire d="M51 321V412" />
      <Wire d="M1034 435V518" />
      <MathLabel x={972} y={541} tex={`y\\in\\mathbb R^{${m.dim}}`} />
    </>
  )
}
