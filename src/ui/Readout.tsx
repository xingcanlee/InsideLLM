import { Formula } from "./Formula"
import { range } from "../domain/model"
import { Add, MathLabel, Matrix, Summation, Wire } from "./Glyphs"
import { SignalBars } from "./Projections"

// Each horizontal band is one selectable logical operator. The four products
// share the "reduce" node and don't create fictitious execution boundaries.
const bands: Record<string, [number, number]> = {
  x: [0, 64],
  pre: [64, 58],
  reduce: [122, 114],
  norm: [236, 146],
}
export function readoutBox(id: string, multi: boolean) {
  const [top, height] = bands[id]
  return { x: 0, y: !multi && id === "norm" ? 64 : top, width: 584, height }
}
export function ReadoutRow(p: {
  id: string
  multi: boolean
  unitOffset?: boolean
  local: boolean
  name: string
  shape: string
}) {
  const lanes = range(p.multi ? 4 : 1).map((i) => (p.multi ? 197 + 113 * i : 345))
  const h = bands[p.id][1]
  return (
    <>
      <text x="14" y={h / 2 - 2} class="rowTitle">
        {p.name}
      </text>
      <foreignObject x="14" y={h / 2 + 3} width="127" height="29">
        <div class="rowShape">
          <Formula tex={p.shape} />
        </div>
      </foreignObject>
      {p.id === "x" &&
        lanes.map((x, i) => (
          <g>
            <MathLabel x={x - 51} y={31} tex={p.multi ? "x_" + i : "x"} />
            <Matrix
              x={x - 32}
              y={19}
              rows={2}
              cols={6}
              size={11}
              fill={(r, c) => ["var(--mark)", "var(--pale)", "var(--accent)", "var(--pale)"][(r + c + i) % 4]}
            />
            <path d={`M${x} 42V64`} class="stream" />
          </g>
        ))}
      {p.id === "pre" && (
        <>
          {p.local && <Wire d="M135 0V24H143" />}
          {lanes.map((x, i) => (
            <g>
              <path class="stream" d={`M${x} 0V58`} />
              <MathLabel x={x - 38} y={24} tex={"p_" + i} />
              <path d={`M${x - 37} 42V58`} class="wire" stroke-dasharray="4 3" />
            </g>
          ))}
        </>
      )}
      {p.id === "reduce" && (
        <>
          {lanes.map((x, i) => (
            <g>
              <Wire d={`M${x} 0v14`} />
              <Wire dashed d={`M${x - 37} 0V30H${x - 16}`} />
              <Add x={x} y={30} times />
              <path class="stream" d={`M${x} 45C${x} 78 ${334 + 22 * i} 51 ${358 + 5 * i} 82`} />
            </g>
          ))}
          <Summation x={366} y={84} />
          <MathLabel x={404} y={86} tex="z" />
          <path d="M366 100V114" class="stream" />
        </>
      )}
      {p.id === "norm" && (
        <>
          <Wire d={`M${p.multi ? 366 : 345} 0V13H177V39`} />
          <SignalBars x={154} y={69} scale={0.8} />
          <MathLabel x={176} y={109} tex={p.multi ? "z" : "x"} />
          <Wire d="M206 69H350" />
          <circle cx="228" cy="69" r="3" fill="currentColor" />
          <path d="M228 69V114H239" class="wire" />
          <MathLabel x={299} y={114} tex={`(\\overline{${p.multi ? "z" : "x"}^2}+\\varepsilon)^{-1/2}`} />
          <Wire d="M359 114H366V85" />
          <Add x={366} y={69} times />
          <Wire d="M381 69H425" />
          <MathLabel x={441} y={29} tex={p.unitOffset ? "1+\\gamma" : "\\gamma"} />
          <Wire dashed d="M441 43V52" />
          <Add x={441} y={69} times />
          <Wire d="M456 69H487" />
          <SignalBars x={493} y={69} normalized scale={1.06} />
          <MathLabel x={524} y={109} tex="h" />
        </>
      )}
    </>
  )
}
