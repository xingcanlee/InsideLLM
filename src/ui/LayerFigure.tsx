import { MemoryPath, TapPath, DraftHead, SparsePath, ExpertPath, TokenTable } from "./DeepSeekPaths"
import { MultiStream, streamHeight, streamInputHeight, hasInput, extraHeight } from "./MultiStream"
import { DensePath, SingleStream, Weight, SignalBars } from "./Projections"
import type { Context, View } from "../controller"
import { denseName, moeName, attnRes, range, inLoop, type Model } from "../domain/model"
import { paths } from "../domain/steps"
import { Matrix, Area, Add, MathLabel, Wire } from "./Glyphs"

const head = (ctx: Context) => ctx.steps.some((s) => s.id === "head")
const cache = (ctx: Context) => ctx.l.draft && ctx.phase === "prefill"
export const layerHeight = (m: Model) => (m.streams === 1 ? 560 : streamHeight(m))
function Attention(p: View) {
  const { l, m } = p.ctx
  if (l.attention === "GQA")
    return (
      <Area {...p} id="attn" x={504} y={5} w={392} h={136}>
        <rect class="field" x="516" y="15" width="369" height="122" />
        <text x="535" y="46" class="symbol">
          GQA
        </text>
        {["Q", "K", "V"].map((name, i) => {
          const n = i ? m.kvHeads : m.heads
          const y = 44 + i * 32
          return (
            <g>
              <text x="616" y={y + 5} class="mid">
                {n} {name}
              </text>
              {range(n).map((j) => (
                <rect
                  x={649 + (j * 117) / n}
                  y={y - 9}
                  width={117 / n - 1}
                  height="18"
                  fill={Math.floor((j * m.kvHeads) / n) % 2 ? "var(--pale)" : "var(--mark)"}
                />
              ))}
              <path class="wire" d={`M766 ${y} Q783 ${y} 795 76`} />
            </g>
          )
        })}
        <Matrix
          x={796}
          y={44}
          rows={8}
          cols={8}
          size={8}
          fill={(r, c) => (c <= r ? "var(--mark)" : "var(--pale)")}
        />
      </Area>
    )
  const names = paths(m, l)
  return (
    <Area {...p} id="attn" x={504} y={5} w={392} h={136}>
      <path d="M516 15H885V137H516Z" class="boundary" />
      <text class="symbol" x="535" y="45">
        {l.attention}
      </text>
      <text x="535" y="105" class="note">
        {inLoop(m, l) ? `第 2 轮 SWA ${m.loop!.window}` : l.ratio ? "步长 " + l.ratio : m.heads + " heads"}
      </text>
      {names.map((name, i) => {
        const x = names.length === 1 ? 757 : 712 + i * 107
        return (
          <g>
            <Matrix
              x={x - 36}
              y={29}
              rows={8}
              cols={9}
              size={8}
              fill={(r, c) => {
                const a = l.attention
                const filled =
                  l.draft ||
                  (i === 0
                    ? a === "DSA" || a === "MLA"
                      ? c < 6
                      : c <= r + 1 && c > r - 3
                    : a === "HCA" || a === "MLA"
                      ? c <= r + 1
                      : (a === "GDN" || a === "KDA" || c <= r + 1) && (r * 3 + c * 7) % 9 < 3)
                return filled ? "var(--mark)" : "var(--color-matrix-empty)"
              }}
            />
            <text class="caption" x={x} y="117">
              {name.split(" / ")[0]}
            </text>
          </g>
        )
      })}
    </Area>
  )
}
function CompactFFN(p: View) {
  const moe = p.ctx.l.experts > 0
  return (
    <Area {...p} id="ffn" x={504} y={5} w={392} h={136}>
      <rect class="field" x="516" y="15" width="369" height="122" />
      <text class="symbol" x="523" y="35">
        {moe ? moeName(p.ctx.m) : denseName(p.ctx.m)}
      </text>
      {moe ? (
        <g transform="translate(525 45) scale(.55)">
          <ExpertPath {...p} />
        </g>
      ) : (
        <g transform="translate(367 4) scale(.53)">
          <DensePath {...p} />
        </g>
      )}
    </Area>
  )
}
// Keep the cache below its projection. A single vertical path fits the narrow layout.
function CacheWrite(p: View & { narrow?: boolean }) {
  const width = p.narrow ? 337 : 460
  const height = p.narrow ? 428 : 290
  const center = width / 2
  return (
    <Area {...p} id="attn" x={0} y={0} w={width} h={height}>
      <rect class="field" x="6" y="12" width={width - 12} height={height - 18} />
      <rect x="22" y="1" width="56" height="22" fill="var(--color-paper)" />
      <text class="heading" x="32" y="18">
        SWA
      </text>
      {p.narrow ? (
        <>
          <MathLabel x={center} y={42} width={88} tex={"x_{\\mathrm{main}}"} />
          <Wire d="M168.5 59V83" />
          <Weight x={center} y={110} rows={6} cols={7} label="W_{kv}" labelSide />
          <Wire d="M168.5 138V164" />
          <SignalBars x={139} y={193} normalized />
          <text class="caption" x="223" y="198">
            Norm
          </text>
          <Wire d="M168.5 215V236" />
          <text class="mid" x={center} y="255">
            RoPE
          </text>
          <Wire d="M168.5 264V278" />
        </>
      ) : (
        <>
          <MathLabel x={62} y={65} width={88} tex={"x_{\\mathrm{main}}"} />
          <Wire d="M100 65H138" />
          <Weight x={171} y={65} rows={6} cols={7} label="W_{kv}" />
          <Wire d="M202 65H249" />
          <SignalBars x={257} y={65} normalized />
          <text class="caption" x="286" y="102">
            Norm
          </text>
          <Wire d="M323 65H363" />
          <text class="mid" x="395" y="70">
            RoPE
          </text>
          <Wire d="M395 81V120H230V139" />
        </>
      )}
      <TokenTable x={center - 123.5} y={height - 145} rows={8} cols={19} size={13} selected={6} />
      <text class="caption" x={center} y={height - 19}>
        DS{p.ctx.l.index} · KV cache · {p.ctx.m.window}
      </text>
    </Area>
  )
}

export function LayerFigure(p: View) {
  if (cache(p.ctx) && !hasInput(p.ctx)) return <CacheWrite {...p} />
  if (p.ctx.m.streams > 1) return <MultiStream {...p} />
  return (
    <SingleStream
      {...p}
      otherAttention={() => (p.ctx.l.attention === "MSA" ? <SparsePath {...p} /> : <Attention {...p} />)}
      otherFFN={() => <ExpertPath {...p} />}
    />
  )
}
const narrowStart = 38,
  narrowBody = 2 * 246 + 18,
  inputHeight = 116,
  headHeight = 85
export function layerAnchorY(ctx: Context, narrow: boolean) {
  return hasInput(ctx) ? (narrow ? inputHeight : streamInputHeight) : 0
}
export const narrowHeight = (m: Model) =>
  narrowStart + narrowBody + 24 + extraHeight(m, inputHeight, headHeight)
export function NarrowLayer(p: View) {
  const { m, l } = p.ctx,
    multi = m.streams > 1,
    start = narrowStart + layerAnchorY(p.ctx, true),
    end = start + narrowBody + (head(p.ctx) ? headHeight : 0)
  return (
    <>
      {!cache(p.ctx) && (
        <>
          <MathLabel
            x={90}
            y={16}
            tex={multi ? `X\\in\\mathbb{R}^{4\\times ${m.dim}}` : `x\\in\\mathbb{R}^{${m.dim}}`}
          />
          {range(m.streams).map((i) => (
            <path class="stream" d={`M${50 + (i - (m.streams - 1) / 2) * 5} ${narrowStart}V${end}`} />
          ))}
          <Wire d={`M50 ${end}v14`} />
        </>
      )}
      {hasInput(p.ctx) && (
        <Area {...p} id={l.draft ? "taps" : "memory"} x={69} y={28} w={337} h={118}>
          <rect class="field" x="75" y="35" width="325" height="102" />
          <text class="symbol" x="85" y="54">
            {l.draft ? "DSpark" : l.ple ? "PLE" : "Engram"}
          </text>
          <g transform="translate(82 58) scale(.49)">
            {l.draft ? <TapPath {...p} /> : <MemoryPath {...p} />}
          </g>
          {l.draft ? (
            cache(p.ctx) ? (
              <Wire dashed d={`M379 94H405V152H237.5V${start + 33}`} />
            ) : (
              <text class="caption" x="267" y="52">
                KV / DS0, DS1, DS2
              </text>
            )
          ) : (
            <>
              <Wire d={l.ple ? "M385 93H403V146H68" : "M385 112H403V146H68"} />
              <Add x={50} y={146} />
            </>
          )}
        </Area>
      )}
      {cache(p.ctx) ? (
        <g transform={`translate(69 ${start + 24})`}>
          <CacheWrite {...p} narrow />
        </g>
      ) : (
        [false, true].map((ffn, i) => (
          <g transform={`translate(0 ${start + 246 * i})`}>
            <Area {...p} id={ffn ? "mix" : "read"} x={76} y={0} w={310} h={60}>
              {range(m.streams).map((j) => (
                <path
                  class="stream"
                  d={`M${50 + (j - (m.streams - 1) / 2) * 5} 6Q60 ${20 + j * 6} 107 ${20 + j * 6}`}
                />
              ))}
              {multi && (
                <>
                  <path d="M103 7L175 30L103 53Z" class="shape" />
                  <text x="129" y="35" class="mid">
                    pre
                  </text>
                </>
              )}
              <Wire d={multi ? "M176 30H207" : "M107 20Q120 20 123 30H207"} />
              {[-1, 1].map((side) =>
                [12, 22, 34, 16].map((h, j) => (
                  <rect
                    x={278 + side * (52 + 5 * j)}
                    y={30 - h / 2}
                    width="3"
                    height={h}
                    fill="var(--mark)"
                  />
                )),
              )}
              <text x="280" y="35" class="mid">
                {attnRes(m, l, ffn).blocks > 0 ? "AttnRes" : m.gated ? "Gated mix" : "RMSNorm"}
              </text>
              <Wire d="M280 45V72" />
            </Area>
            {multi ? (
              <Area {...p} id={ffn ? "ffn" : "attn"} x={73} y={64} w={329} h={117}>
                <rect class="field" x="75" y="70" width="325" height="111" />
                <text class="symbol" x="83" y="89">
                  {ffn ? "MoE" : l.attention}
                </text>
                <g transform="translate(83 96) scale(.49)">
                  {ffn ? <ExpertPath {...p} /> : <SparsePath {...p} />}
                </g>
              </Area>
            ) : (
              <g transform="translate(-369 60) scale(.86)">
                {ffn ? <CompactFFN {...p} /> : <Attention {...p} />}
              </g>
            )}
            <Area {...p} id={ffn ? "write" : "inject"} x={20} y={182} w={370} h={57}>
              <Wire d={multi ? "M280 180V211H246" : "M280 180V211H67"} />
              {multi && (
                <>
                  <path d="M244 190L165 211L244 232Z" class="shape" />
                  <text x="215" y="216" class="mid">
                    post
                  </text>
                  {!m.gated && (
                    <Matrix
                      x={29}
                      y={93}
                      rows={4}
                      cols={4}
                      size={11}
                      fill={(r, c) => (r === c ? "var(--mark)" : "var(--pale)")}
                    />
                  )}
                </>
              )}
              {multi && <Wire d="M165 211H67" />}
              {attnRes(m, l, ffn).boundary ? (
                <circle cx="50" cy="211" r="5" fill="var(--mark)" />
              ) : (
                <Add x={50} y={211} />
              )}
            </Area>
          </g>
        ))
      )}
      {head(p.ctx) && (
        <Area {...p} id="head" x={35} y={end - 86} w={350} h={80}>
          <g transform={`translate(63 ${end - 85}) scale(.53)`}>
            <DraftHead {...p} />
          </g>
        </Area>
      )}
    </>
  )
}
