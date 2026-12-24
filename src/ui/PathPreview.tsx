import type { JSX } from "@solidjs/web"
import type { View } from "../controller"
import { range, residualName } from "../domain/model"
import { isFFN, isRead } from "../domain/steps"
import { PickRegion, Add, ArrowTip, MathLabel, Wire, Summation } from "./Glyphs"
import { MixingMatrix } from "./MultiStream"
import { SignalBars } from "./Projections"

export function PathPreview(p: { children: JSX.Element }) {
  return (
    <svg
      viewBox="-6 -5 632 160"
      class="paper pathPreview mx-auto mt-5 mb-3.5 block h-auto w-full text-accent group-has-[.picture:empty]/card:mb-0 max-xs:my-2.5"
    >
      <ArrowTip />
      {p.children}
    </svg>
  )
}

export function ResidualPath(p: View) {
  const kind = residualName(p.ctx.m)
  if (kind === "Gated residual" || kind === "iHC")
    return (
      <>
        {range(p.ctx.m.streams).map((i) => (
          <g>
            <path
              d={`M10 ${91 + i * 15}H519Q534 ${91 + i * 15} 540 114M565 114Q578 ${91 + i * 15} 593 ${91 + i * 15}H615`}
              class="stream"
            />
            <path
              d={`M10 ${91 + i * 15}Q40 ${91 + i * 15} 53 ${15 + i * 17}H92Q110 ${15 + i * 17} 124 41`}
              class="stream"
            />
            <rect x="62" y={9 + i * 17} width="13" height="12" fill="var(--mark)" />
          </g>
        ))}
        <Summation x={137} y={41} />
        <Wire d="M153 41H210" />
        <text class="mid" x="271" y="46">
          {kind === "iHC" ? "RMSNorm" : "Gated mean"}
        </text>
        <Wire d="M330 41H370" />
        <rect class="shape" x="373" y="20" width="85" height="42" />
        <text class="mid" x="415" y="46">
          {isFFN(p.c.step()) ? "FFN" : p.ctx.l.attention}
        </text>
        <Wire d="M460 41H535" />
        <Add x={551} y={41} times />
        <MathLabel x={551} y={10} tex={kind === "iHC" ? "q_j" : "q_i"} />
        <Wire d="M551 58V96" />
        <Add x={551} y={114} />
      </>
    )
  const r = p.c.route,
    read = () => isRead(p.c.step())
  return (
    <>
      {range(p.ctx.m.streams).map((i) => (
        <g>
          <path
            d={`M21 ${91 + i * 16}H294M342 ${91 + i * 16}H481Q512 ${91 + i * 16} 531 114`}
            class="stream"
          />
          <path
            class="stream"
            d={`M21 ${91 + i * 16}C66 ${91 + i * 16} 60 ${12 + i * 15} 106 ${12 + i * 15}Q113 ${12 + i * 15} 136 35`}
          />
          <rect x="88" y={6 + i * 15} width="12" height="12" fill={read() ? "var(--mark)" : "var(--pale)"} />
          <path
            d={`M548 114Q559 ${91 + i * 16} 584 ${91 + i * 16}H613`}
            stroke={r.stream === i ? "var(--accent)" : "var(--pale)"}
            stroke-width={r.stream === i ? 3 : 1.8}
            fill="none"
          />
        </g>
      ))}
      <Summation x={148} y={35} />
      <Wire d="M164 35H190" />
      <SignalBars x={193} y={35} normalized scale={0.74} />
      <text class="caption" x="218" y="76">
        RMSNorm
      </text>
      <Wire d="M243 35H281" />
      <rect class="shape" x="284" y="15" width="83" height="40" />
      <text class="mid" x="325" y="40">
        {isFFN(p.c.step()) ? "FFN" : p.ctx.l.attention}
      </text>
      <Wire d="M369 35H456" />
      <MathLabel x={408} y={18} tex="z" />
      <Add x={475} y={35} times />
      <MathLabel x={476} y={73} tex={`q_{${r.stream}}`} />
      <Wire d="M491 35H537V96" />
      <g transform="translate(318 115)">
        <MixingMatrix stream={r.stream} />
        {range(p.ctx.m.streams).map((i) => (
          <PickRegion
            name={`输出流 ${i}`}
            x={-24 + i * 12}
            y={-26}
            w={12}
            h={52}
            selected={i === r.stream}
            pick={() => p.c.show(isFFN(p.c.step()) ? "write" : "inject", { stream: i, tab: 0 })}
          />
        ))}
      </g>
      <MathLabel x={262} y={101} tex="C" />
      <Add x={537} y={114} />
      <MathLabel x={591} y={70} tex={`y_{${r.stream}}`} />
    </>
  )
}
