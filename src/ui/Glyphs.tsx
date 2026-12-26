import { lazy } from "solid-js"
const Formula = lazy(() => import("./Formula"), { export: "Formula" })
import type { View } from "../controller"
import type { StepId } from "../domain/steps"
import type { JSX } from "@solidjs/web"
import { range } from "../domain/model"
export function Target(p: {
  name: string
  hint: string
  action: (node: SVGGElement) => void
  id?: string
  preview?: (node: SVGGElement | null) => void
  expanded?: boolean
  selected?: boolean
  tone?: string
  children: JSX.Element
}) {
  return (
    <g
      class={`target ${p.tone ?? ""}`}
      role="button"
      tabindex="0"
      aria-label={p.name}
      aria-expanded={p.expanded === undefined ? undefined : p.expanded ? "true" : "false"}
      aria-pressed={p.selected === undefined ? undefined : p.selected ? "true" : "false"}
      data-step={p.id}
      onPointerMove={(e) => {
        // Moving a pinned preview can uncover a different tile under a stationary pointer.
        if (e.pointerType !== "touch" && !e.buttons) p.preview?.(e.currentTarget)
      }}
      onPointerLeave={() => p.preview?.(null)}
      onFocus={(e) => p.preview?.(e.currentTarget)}
      onBlur={() => p.preview?.(null)}
      aria-description={p.hint}
      onClick={(e) => p.action(e.currentTarget)}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault()
          p.action(e.currentTarget)
        }
      }}
    >
      {!p.preview && <title>{p.hint}</title>}
      {p.children}
    </g>
  )
}
export function ArrowTip() {
  return (
    <defs>
      <marker id="arr" orient="auto" markerWidth="7" markerHeight="7" refX="6" refY="3.5" viewBox="0 0 7 7">
        <path d="M0.4 0.7L6.6 3.5L0.4 6.3L1.7 3.5Z" fill="var(--color-wire-arrow)" />
      </marker>
    </defs>
  )
}
export function Wire(p: { d: string; dashed?: boolean }) {
  return <path class="wire" d={p.d} stroke-dasharray={p.dashed ? "5 4" : undefined} marker-end="url(#arr)" />
}
export function Matrix(p: {
  x: number
  y: number
  rows: number
  cols: number
  size: number
  fill: (r: number, c: number) => string
}) {
  return (
    <g transform={`translate(${p.x} ${p.y})`}>
      {range(p.rows).map((i) =>
        range(p.cols).map((j) => (
          <rect x={j * p.size} y={i * p.size} width={p.size - 1} height={p.size - 1} fill={p.fill(i, j)} />
        )),
      )}
    </g>
  )
}
export function MathLabel(p: { x: number; y: number; tex: string; width?: number }) {
  return (
    <foreignObject
      pointer-events="none"
      x={p.x - (p.width ?? 160) / 2}
      y={p.y - 17}
      width={p.width ?? 160}
      height="34"
    >
      <div class="mathLabel">
        <Formula tex={p.tex} />
      </div>
    </foreignObject>
  )
}
export function Summation(p: { x: number; y: number }) {
  return (
    <g>
      <circle cx={p.x} cy={p.y} r="16" class="shape" />
      <MathLabel x={p.x} y={p.y} tex={"\\Sigma"} />
    </g>
  )
}
export function Add(p: { x: number; y: number; times?: boolean }) {
  return (
    <g transform={`translate(${p.x} ${p.y})`}>
      <circle r="15" fill="var(--color-paper)" stroke="currentColor" stroke-width="1.55" />
      <path
        d="M-7.5 0H7.5M0 -7.5V7.5"
        transform={p.times ? "rotate(45)" : ""}
        stroke="currentColor"
        stroke-width="1.75"
        stroke-linecap="round"
      />
    </g>
  )
}
export function Area(
  p: View & { id: StepId; x: number; y: number; w: number; h: number; children: JSX.Element },
) {
  const s = p.ctx.steps.find((t) => t.id === p.id)!
  return (
    <Target
      name={
        s.part === "mhc"
          ? `${p.id === "mix" || p.id === "write" ? "FFN" : p.ctx.l.attention} / ${s.name}`
          : s.name + " / " + s.sub
      }
      selected={p.c.route.view === "module" && p.c.route.step === s.id}
      id={s.id}
      hint={s.body}
      tone={s.part}
      action={() => p.c.show(s.id)}
    >
      <rect class="hotspot" x={p.x} y={p.y} width={p.w} height={p.h} />
      {p.children}
    </Target>
  )
}
export function PickRegion(p: {
  x: number
  y: number
  w: number
  h: number
  name: string
  selected: boolean
  pick: () => void
}) {
  return (
    <rect
      role="button"
      tabindex="0"
      class="pickRegion"
      x={p.x}
      y={p.y}
      width={p.w}
      height={p.h}
      aria-label={p.name}
      aria-pressed={p.selected ? "true" : "false"}
      onClick={p.pick}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault()
          p.pick()
        }
      }}
    >
      <title>{p.name}</title>
    </rect>
  )
}
