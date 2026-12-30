import type { JSX } from "@solidjs/web"
import { createMemo, For, Show } from "solid-js"
import { Formula } from "../../Formula"
import type { NodeInspectInfo } from "./spec"

export type FlowTone = "blue" | "teal" | "orange" | "slate" | "rose"

const STROKE: Record<FlowTone, string> = {
  blue: "var(--color-primary)",
  teal: "var(--color-latent)",
  orange: "var(--color-hit)",
  slate: "var(--color-ink-mark)",
  rose: "var(--color-ink-strong)",
}

const WASH: Record<FlowTone, string> = {
  blue: "var(--color-primary-soft)",
  teal: "var(--color-latent-soft)",
  orange: "var(--color-hit-soft)",
  slate: "var(--color-surface-subtle)",
  rose: "var(--color-surface-subtle)",
}

const PALE: Record<FlowTone, string> = {
  blue: "var(--color-primary-border)",
  teal: "var(--color-latent-border)",
  orange: "var(--color-hit-border)",
  slate: "var(--color-line-strong)",
  rose: "var(--color-line-strong)",
}

function hashFloat(seed: number): number {
  let x = (seed | 0) * 2654435761
  x = ((x >>> 16) ^ x) * 0x45d9f3b
  x = ((x >>> 16) ^ x) * 0x45d9f3b
  return (((x >>> 16) ^ x) >>> 0) / 4294967295
}

/** Generate crisp single-hue deterministic heatmap intensities in [0, 1] with guaranteed contrast */
function seededActivations(seed: number, count: number): number[] {
  const raw = Array.from({ length: count }, (_, i) => {
    const r = hashFloat(seed * 31 + i * 97 + 13)
    return 0.14 + r * 0.72
  })
  // Ensure at least one deep peak and one light valley so every row reads with clear tonal variation
  const peakIdx = Math.abs(seed * 7 + 3) % count
  raw[peakIdx] = 0.94
  if (count >= 3) {
    const lowIdx = (peakIdx + Math.max(1, Math.floor(count / 2))) % count
    raw[lowIdx] = 0.08
  }
  return raw
}

export function segmentFill(val: number, tone: FlowTone): string {
  const clamped = Math.max(0, Math.min(1, val))
  const pct = Math.round(12 + clamped * 76)
  const baseColor = tone === "slate" ? "var(--color-ink-mark)" : STROKE[tone]
  return `color-mix(in srgb, ${baseColor} ${pct}%, var(--color-paper))`
}

export function toneStroke(t: FlowTone): string {
  return STROKE[t]
}
export function toneWash(t: FlowTone): string {
  return WASH[t]
}
export function tonePale(t: FlowTone): string {
  return PALE[t]
}

/** Explicit inline CSS text helper so `.explorer .paper text` never overrides our typographic scale */
export function svgTextStyle(
  size: number,
  weight: 400 | 500 | 600 | 700 = 600,
  mono = false,
): JSX.CSSProperties {
  return {
    "font-size": `${size}px`,
    "font-weight": weight,
    "font-family": mono ? "var(--font-mono)" : "var(--font-sans)",
  }
}

export function FlowDefs() {
  const tones: FlowTone[] = ["blue", "teal", "orange", "slate", "rose"]
  return (
    <defs>
      <For each={tones}>
        {(t) => (
          <marker
            id={`arrow-${t}`}
            viewBox="0 0 10 10"
            refX="8.2"
            refY="5"
            markerWidth="6.5"
            markerHeight="6.5"
            orient="auto-start-reverse"
          >
            <path d="M 0.8 1.5 L 8.6 5 L 0.8 8.5 L 2.5 5 z" fill={STROKE[t]} />
          </marker>
        )}
      </For>
    </defs>
  )
}

export function SvgMath(p: {
  x: number
  y: number
  w?: number
  h?: number
  tex: string
  color?: string
  size?: number
  align?: "center" | "left" | "right"
}) {
  const w = () => p.w ?? 160
  const h = () => p.h ?? 26
  const fx = () => (p.align === "left" ? p.x : p.align === "right" ? p.x - w() : p.x - w() / 2)
  return (
    <foreignObject
      x={fx()}
      y={p.y - h() / 2}
      width={w()}
      height={h()}
      class="pointer-events-none overflow-visible"
    >
      <div
        class="flex h-full w-full items-center whitespace-nowrap"
        style={{
          "justify-content": p.align === "left" ? "flex-start" : p.align === "right" ? "flex-end" : "center",
          color: p.color ?? "var(--color-ink)",
          "font-size": `${p.size ?? 13}px`,
          "line-height": 1,
        }}
      >
        <Formula tex={p.tex} />
      </div>
    </foreignObject>
  )
}

export function Reveal(p: { show: boolean; dim?: boolean; children: JSX.Element }) {
  return (
    <g
      data-flow-focus={p.show && !p.dim ? "" : undefined}
      class="motion-safe:transition-opacity motion-safe:duration-200 motion-safe:ease-out"
      style={{
        opacity: p.show ? (p.dim ? 0.38 : 1) : 0,
        display: p.show ? undefined : "none",
        "pointer-events": p.show ? "auto" : "none",
      }}
    >
      {p.children}
    </g>
  )
}

// Keep pointer, touch and keyboard activation identical for all inspectable SVG marks.
export function Inspectable(p: {
  children: JSX.Element
  opacity?: number
  inspect?: NodeInspectInfo
  onInspect?: (info: NodeInspectInfo | null, pin?: boolean) => void
  onClick?: () => void
  action?: string
}) {
  const enabled = () => !!(p.onClick || (p.inspect && p.onInspect))
  const preview = (show: boolean) => {
    if (p.inspect) p.onInspect?.(show ? p.inspect : null)
  }
  const activate = () => {
    if (p.onClick) p.onClick()
    else if (p.inspect) p.onInspect?.(p.inspect, true)
  }
  return (
    <g
      opacity={p.opacity}
      class={
        enabled() ? "group cursor-pointer focus-visible:outline-2 focus-visible:outline-primary" : undefined
      }
      role={enabled() ? "button" : undefined}
      tabindex={enabled() ? 0 : -1}
      data-flow-operation=""
      data-inspect-id={p.inspect?.id}
      aria-label={enabled() ? (p.action ?? `查看 ${p.inspect?.title}`) : undefined}
      onClick={activate}
      onMouseEnter={() => preview(true)}
      onMouseLeave={() => preview(false)}
      onFocus={() => preview(true)}
      onBlur={() => preview(false)}
      onKeyDown={(e) => {
        if (enabled() && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault()
          activate()
        }
      }}
    >
      {p.children}
    </g>
  )
}

// Illustrative scores are normalized exactly, including an optional zero-logit sink.
export const sampleScores = [0.32, 0.9, 0.46, 0.14, 0.68]
export function sampleWeights(sink: boolean, scores = sampleScores) {
  const terms = scores.map(Math.exp)
  const denominator = terms.reduce((a, b) => a + b, sink ? 1 : 0)
  return terms.map((v) => v / denominator)
}

export function VectorBar(p: {
  x: number
  y: number
  w: number
  h?: number
  segments?: number
  tone: FlowTone
  tailSegments?: number
  tailTone?: FlowTone
  /** Optional explicit normalized intensities in [0, 1] per segment */
  values?: number[]
  /** Optional deterministic seed for unique per-vector/per-row single-hue heatmaps */
  seed?: number
  stacked?: number
  stackLabel?: string
  topTex?: string
  topLabel?: string
  bottomTex?: string
  bottomLabel?: string
  highlight?: boolean
  dim?: boolean
  inspect?: NodeInspectInfo
  onInspect?: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const h = () => p.h ?? 22
  const segs = () => (p.values ? p.values.length : (p.segments ?? 6))
  const tail = () => (p.values ? 0 : (p.tailSegments ?? 0))
  const totalSegs = () => segs() + tail()
  const stackCount = () => p.stacked ?? 0
  const segW = () => p.w / totalSegs()
  const autoSeed = () => p.seed ?? Math.round(p.x * 13 + p.y * 37 + p.w * 7)
  const mainValues = createMemo(() => p.values ?? seededActivations(autoSeed(), segs()))
  const tailValues = createMemo(() => (tail() > 0 ? seededActivations(autoSeed() + 911, tail()) : []))
  const clipId = () => `clip-${Math.round(p.x)}-${Math.round(p.y)}-${Math.round(p.w)}-${p.tone}-${autoSeed()}`

  return (
    <Inspectable inspect={p.inspect} onInspect={p.onInspect} opacity={p.dim ? 0.35 : 1}>
      <Show when={stackCount() > 0}>
        <For
          each={Array.from({ length: Math.min(3, stackCount()) }, (_, i) => Math.min(3, stackCount()) - i)}
        >
          {(layer) => (
            <rect
              x={p.x + layer * 4}
              y={p.y - layer * 3.5}
              width={p.w}
              height={h()}
              rx="2"
              fill={WASH[p.tone]}
              stroke={PALE[p.tone]}
              stroke-width="1.1"
            />
          )}
        </For>
      </Show>

      <clipPath id={clipId()}>
        <rect x={p.x} y={p.y} width={p.w} height={h()} rx="2" />
      </clipPath>
      <g clip-path={`url(#${clipId()})`}>
        <For each={Array.from({ length: totalSegs() }, (_, i) => i)}>
          {(i) => {
            const fill = () =>
              i >= segs()
                ? segmentFill(tailValues()[i - segs()] ?? 0.5, p.tailTone ?? "orange")
                : segmentFill(mainValues()[i] ?? 0.5, p.tone)
            return <rect x={p.x + i * segW()} y={p.y} width={segW() + 0.5} height={h()} fill={fill()} />
          }}
        </For>
        <For each={Array.from({ length: Math.max(0, totalSegs() - 1) }, (_, i) => i + 1)}>
          {(i) => (
            <line
              x1={p.x + i * segW()}
              y1={p.y}
              x2={p.x + i * segW()}
              y2={p.y + h()}
              stroke="var(--color-paper)"
              stroke-opacity="0.7"
              stroke-width="1"
            />
          )}
        </For>
      </g>

      <rect
        x={p.x}
        y={p.y}
        width={p.w}
        height={h()}
        rx="2"
        fill="none"
        stroke={p.highlight ? "var(--color-hit)" : STROKE[p.tone]}
        stroke-width={p.highlight ? "2.1" : "1.3"}
      />

      <Show when={p.topTex}>
        {(t) => (
          <SvgMath
            x={p.x + p.w / 2}
            y={p.y - 14 - stackCount() * 2}
            w={Math.max(p.w + 56, 128)}
            tex={t()}
            color={STROKE[p.tone]}
            size={12.5}
          />
        )}
      </Show>
      <Show when={!p.topTex && p.topLabel}>
        {(lbl) => (
          <text
            x={p.x + p.w / 2}
            y={p.y - 8 - stackCount() * 2}
            text-anchor="middle"
            fill="var(--color-ink)"
            style={svgTextStyle(12, 600)}
          >
            {lbl()}
          </text>
        )}
      </Show>
      <Show when={p.stackLabel}>
        {(lbl) => (
          <text
            x={p.x + p.w + 8}
            y={p.y - stackCount() * 2 + 2}
            text-anchor="start"
            fill={STROKE[p.tone]}
            style={svgTextStyle(11, 700, true)}
          >
            {lbl()}
          </text>
        )}
      </Show>

      <Show when={p.bottomTex}>
        {(t) => (
          <SvgMath
            x={p.x + p.w / 2}
            y={p.y + h() + 14}
            w={Math.max(p.w + 72, 140)}
            tex={t()}
            color="var(--color-soft)"
            size={11.5}
          />
        )}
      </Show>
      <Show when={!p.bottomTex && p.bottomLabel}>
        {(lbl) => (
          <text
            x={p.x + p.w / 2}
            y={p.y + h() + 16}
            text-anchor="middle"
            fill="var(--color-soft)"
            style={svgTextStyle(11.5, 500, true)}
          >
            {lbl()}
          </text>
        )}
      </Show>
    </Inspectable>
  )
}

export function WeightBox(p: {
  x: number
  y: number
  w?: number
  h?: number
  tex: string
  dimTex?: string
  tone: FlowTone
  stacked?: number
  stackLabel?: string
  onClick?: () => void
  inspect?: NodeInspectInfo
  onInspect?: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const w = () => p.w ?? 52
  const h = () => p.h ?? 44
  const stackCount = () => p.stacked ?? 0
  return (
    <Inspectable inspect={p.inspect} onInspect={p.onInspect} onClick={p.onClick}>
      <Show when={stackCount() > 0}>
        <For
          each={Array.from({ length: Math.min(3, stackCount()) }, (_, i) => Math.min(3, stackCount()) - i)}
        >
          {(layer) => (
            <rect
              x={p.x + layer * 4}
              y={p.y - layer * 4}
              width={w()}
              height={h()}
              rx="5"
              fill={WASH[p.tone]}
              stroke={PALE[p.tone]}
              stroke-width="1.1"
            />
          )}
        </For>
      </Show>
      <rect
        x={p.x}
        y={p.y}
        width={w()}
        height={h()}
        rx="5"
        fill="var(--color-paper)"
        stroke={STROKE[p.tone]}
        stroke-width="1.5"
        class="transition-[stroke-width] duration-150 ease-out group-hover:stroke-[2]"
      />
      <rect
        x={p.x + 1.5}
        y={p.y + 1.5}
        width={w() - 3}
        height={h() - 3}
        rx="3.5"
        fill={WASH[p.tone]}
        fill-opacity="0.45"
      />
      <SvgMath
        x={p.x + w() / 2}
        y={p.y + h() / 2}
        w={w() + 12}
        tex={p.tex}
        color="var(--color-ink)"
        size={14.5}
      />
      <Show when={p.stackLabel}>
        {(lbl) => (
          <SvgMath
            x={p.x + w() / 2 + stackCount() * 2}
            y={p.y - stackCount() * 4 - 11}
            w={88}
            tex={lbl()}
            color={STROKE[p.tone]}
            size={11}
          />
        )}
      </Show>
      <Show when={p.dimTex}>
        {(t) => (
          <SvgMath
            x={p.x + w() / 2}
            y={p.y + h() + 14}
            w={Math.max(w() + 64, 124)}
            tex={t()}
            color="var(--color-soft)"
            size={11.5}
          />
        )}
      </Show>
    </Inspectable>
  )
}

export function CacheStack(p: {
  x: number
  y: number
  w: number
  h: number
  title: string
  rows: { label?: string; labelTex?: string; highlighted?: boolean; dim?: boolean; values?: number[] }[]
  tone: FlowTone
  tailSegments?: number
  tailTone?: FlowTone
  seed?: number
  footerTex?: string
  footerNote?: string
  stacked?: number
  badgeText?: string
  onClick?: () => void
  inspect?: NodeInspectInfo
  onInspect?: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const stackCount = () => p.stacked ?? 0
  const rowCount = () => Math.max(1, p.rows.length)
  const padTop = 32
  const availH = () => Math.max(24, p.h - padTop - (p.footerTex ? 30 : 12))
  const rowGap = 5
  const rowH = () => Math.min(20, Math.max(12, (availH() - (rowCount() - 1) * rowGap) / rowCount()))
  const labelW = () => (p.rows.some((r) => r.label || r.labelTex) ? 54 : 0)
  const barX = () => p.x + 12 + labelW()
  const barW = () => p.w - 24 - labelW()

  return (
    <Inspectable inspect={p.inspect} onInspect={p.onInspect} onClick={p.onClick}>
      <Show when={stackCount() > 0}>
        <For
          each={Array.from({ length: Math.min(2, stackCount()) }, (_, i) => Math.min(2, stackCount()) - i)}
        >
          {(layer) => (
            <rect
              x={p.x + layer * 5}
              y={p.y - layer * 5}
              width={p.w}
              height={p.h}
              rx="6"
              fill={WASH[p.tone]}
              stroke={PALE[p.tone]}
              stroke-width="1"
            />
          )}
        </For>
      </Show>

      <rect
        x={p.x}
        y={p.y}
        width={p.w}
        height={p.h}
        rx="6"
        fill="var(--color-paper)"
        stroke={STROKE[p.tone]}
        stroke-width="1.35"
        class="transition-[stroke-width] duration-150 ease-out group-hover:stroke-[1.9]"
      />
      <rect
        x={p.x + 1.5}
        y={p.y + 1.5}
        width={p.w - 3}
        height={p.h - 3}
        rx="4.5"
        fill={WASH[p.tone]}
        fill-opacity="0.18"
      />

      {/* Integrated scientific header strip — eliminates protruding pill stickers */}
      <line
        x1={p.x + 1}
        y1={p.y + 25}
        x2={p.x + p.w - 1}
        y2={p.y + 25}
        stroke={PALE[p.tone]}
        stroke-width="0.85"
      />
      <text
        x={p.badgeText ? p.x + 11 : p.x + p.w / 2}
        y={p.y + 17}
        text-anchor={p.badgeText ? "start" : "middle"}
        fill={STROKE[p.tone]}
        style={{ ...svgTextStyle(11, 700), "letter-spacing": "0.02em" }}
      >
        {p.title}
      </text>

      <Show when={p.badgeText}>
        {(b) => (
          <text
            x={p.x + p.w - 10}
            y={p.y + 17}
            text-anchor="end"
            fill="var(--color-soft)"
            style={svgTextStyle(10.5, 600, true)}
          >
            {b()}
          </text>
        )}
      </Show>

      <Show when={p.rows.length === 0}>
        <text
          x={p.x + p.w / 2}
          y={p.y + p.h / 2 + 4}
          text-anchor="middle"
          fill="var(--color-soft)"
          style={svgTextStyle(12, 500)}
        >
          暂无缓存条目
        </text>
      </Show>
      <For each={Array.from({ length: p.rows.length }, (_, i) => i)}>
        {(i) => {
          const row = () => p.rows[i]
          const ry = () => p.y + padTop + i * (rowH() + rowGap)
          return (
            <g>
              <Show when={row().labelTex}>
                {(t) => (
                  <SvgMath
                    x={barX() - 6}
                    y={ry() + rowH() / 2}
                    w={labelW()}
                    align="right"
                    tex={t()}
                    color={row().dim ? "var(--color-faint)" : "var(--color-body)"}
                    size={11}
                  />
                )}
              </Show>
              <Show when={!row().labelTex && row().label}>
                {(lbl) => (
                  <text
                    x={barX() - 7}
                    y={ry() + rowH() / 2 + 4}
                    text-anchor="end"
                    fill={row().dim ? "var(--color-faint)" : "var(--color-soft)"}
                    style={svgTextStyle(11, 500)}
                  >
                    {lbl()}
                  </text>
                )}
              </Show>
              <VectorBar
                x={barX()}
                y={ry()}
                w={barW()}
                h={rowH()}
                segments={p.tailSegments ? 5 : 6}
                tailSegments={p.tailSegments}
                tailTone={p.tailTone}
                values={row().values}
                seed={(p.seed ?? Math.round(p.x + p.y)) * 19 + i * 43 + 7}
                tone={p.tone}
                highlight={row().highlighted}
                dim={row().dim}
              />
            </g>
          )
        }}
      </For>

      <Show when={p.footerTex}>
        {(t) => (
          <SvgMath
            x={p.x + p.w / 2}
            y={p.y + p.h - 14}
            w={p.w - 12}
            tex={t()}
            color="var(--color-ink)"
            size={12}
          />
        )}
      </Show>
      <Show when={p.footerNote}>
        {(note) => (
          <text
            x={p.x + p.w / 2}
            y={p.y + p.h + 15}
            text-anchor="middle"
            fill={STROKE[p.tone]}
            style={svgTextStyle(11, 600)}
          >
            {note()}
          </text>
        )}
      </Show>
    </Inspectable>
  )
}

export function OpCircle(p: {
  cx: number
  cy: number
  r?: number
  tex: string
  tone?: FlowTone
  subTex?: string
}) {
  const r = () => p.r ?? 15
  const tone = () => p.tone ?? "slate"
  return (
    <g data-flow-operation="">
      <circle
        cx={p.cx}
        cy={p.cy}
        r={r()}
        fill="var(--color-paper)"
        stroke={STROKE[tone()]}
        stroke-width="1.7"
      />
      <SvgMath x={p.cx} y={p.cy} w={r() * 2} h={r() * 2} tex={p.tex} color="var(--color-ink)" size={16} />
      <Show when={p.subTex}>
        {(t) => (
          <SvgMath
            x={p.cx}
            y={p.cy + r() + 24}
            w={140}
            h={34}
            tex={t()}
            color="var(--color-body)"
            size={12}
          />
        )}
      </Show>
    </g>
  )
}

export function ModuleBox(p: {
  x: number
  y: number
  w: number
  h: number
  title?: string
  titleTex?: string
  subtitle?: string
  subtitleTex?: string
  tone?: FlowTone
  clickable?: boolean
  drillLabel?: string
  active?: boolean
  onClick?: () => void
  inspect?: NodeInspectInfo
  onInspect?: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const tone = () => p.tone ?? "slate"
  const isClickable = () => Boolean(p.onClick || p.clickable)
  const showDrillFooter = () => isClickable() && p.drillLabel !== ""
  const footerH = () => (showDrillFooter() ? 19 : 0)
  const bodyH = () => p.h - footerH()
  const hasSub = () => Boolean(p.subtitle || p.subtitleTex)
  // Leave room for superscripts above a formula in taller modules.
  const titleGap = () => (p.subtitleTex && bodyH() >= 60 ? 8 : 4)
  const clipId = () => `mod-clip-${Math.round(p.x)}-${Math.round(p.y)}-${Math.round(p.w)}-${Math.round(p.h)}`
  return (
    <Inspectable
      inspect={p.inspect}
      onInspect={p.onInspect}
      onClick={p.onClick}
      action={p.onClick ? `展开 ${p.title ?? p.drillLabel ?? "模块"} 内部结构` : undefined}
    >
      <clipPath id={clipId()}>
        <rect x={p.x + 1} y={p.y + 1} width={p.w - 2} height={p.h - 2} rx="5" />
      </clipPath>

      <rect
        x={p.x}
        y={p.y}
        width={p.w}
        height={p.h}
        rx="6"
        fill="var(--color-paper)"
        stroke={STROKE[tone()]}
        stroke-width={p.active ? "2.1" : isClickable() ? "1.6" : "1.35"}
        class={
          isClickable()
            ? "transition-[stroke-width] duration-150 ease-out group-hover:stroke-[2.1]"
            : "transition-[stroke-width] duration-150 ease-out group-hover:stroke-[1.8]"
        }
      />
      <g clip-path={`url(#${clipId()})`}>
        <rect
          x={p.x + 1}
          y={p.y + 1}
          width={p.w - 2}
          height={bodyH() - 1}
          fill={WASH[tone()]}
          fill-opacity={p.active ? "0.8" : isClickable() ? "0.48" : "0.3"}
        />
        <Show when={showDrillFooter()}>
          <rect
            x={p.x + 1}
            y={p.y + bodyH()}
            width={p.w - 2}
            height={footerH()}
            fill={WASH[tone()]}
            fill-opacity="0.95"
          />
          <line
            x1={p.x + 1}
            y1={p.y + bodyH()}
            x2={p.x + p.w - 1}
            y2={p.y + bodyH()}
            stroke={PALE[tone()]}
            stroke-width="1"
          />
        </Show>
      </g>
      <Show
        when={p.titleTex}
        fallback={
          <text
            x={p.x + p.w / 2}
            y={p.y + (hasSub() ? bodyH() / 2 - titleGap() : bodyH() / 2 + 4.5)}
            text-anchor="middle"
            fill="var(--color-ink)"
            style={svgTextStyle(11.5, 700)}
          >
            {p.title}
          </text>
        }
      >
        {(t) => (
          <SvgMath
            x={p.x + p.w / 2}
            y={p.y + (hasSub() ? bodyH() / 2 - 8 : bodyH() / 2)}
            w={p.w - 10}
            tex={t()}
            color="var(--color-ink)"
            size={12}
          />
        )}
      </Show>
      <Show
        when={p.subtitleTex}
        fallback={
          <Show when={p.subtitle}>
            {(sub) => (
              <text
                x={p.x + p.w / 2}
                y={p.y + bodyH() / 2 + 11.5}
                text-anchor="middle"
                fill="var(--color-soft)"
                style={svgTextStyle(10.5, 500)}
              >
                {sub()}
              </text>
            )}
          </Show>
        }
      >
        {(t) => (
          <SvgMath
            x={p.x + p.w / 2}
            y={p.y + bodyH() / 2 + 10.5}
            w={p.w - 10}
            tex={t()}
            color="var(--color-soft)"
            size={10.5}
          />
        )}
      </Show>
      <Show when={showDrillFooter()}>
        <foreignObject x={p.x + 2} y={p.y + bodyH()} width={p.w - 4} height={footerH()}>
          <div
            class="flex h-full w-full items-center justify-center gap-1 whitespace-nowrap select-none"
            style={{ color: STROKE[tone()], "font-size": "10px", "font-weight": 600 }}
          >
            <span>{p.drillLabel ?? "展开内部结构"}</span>
            <svg width="9" height="9" viewBox="0 0 12 12" fill="none" aria-hidden="true">
              <path
                d="M3 9 L9 3 M4.5 3 H9 V7.5"
                stroke="currentColor"
                stroke-width="1.7"
                stroke-linecap="round"
                stroke-linejoin="round"
              />
            </svg>
          </div>
        </foreignObject>
      </Show>
    </Inspectable>
  )
}

export function FlowWire(p: {
  d: string
  tone?: FlowTone
  dashed?: boolean
  width?: number
  arrow?: boolean
  label?: string
  labelX?: number
  labelY?: number
}) {
  const tone = () => p.tone ?? "slate"
  return (
    <g>
      <path
        d={p.d}
        fill="none"
        stroke={STROKE[tone()]}
        stroke-width={p.width ?? 1.55}
        stroke-linecap="round"
        stroke-linejoin="round"
        stroke-dasharray={p.dashed ? "5 4" : undefined}
        marker-end={p.arrow !== false ? `url(#arrow-${tone()})` : undefined}
      />
      <Show when={p.label && p.labelX !== undefined && p.labelY !== undefined}>
        <text
          x={p.labelX}
          y={p.labelY}
          text-anchor="middle"
          fill={STROKE[tone()]}
          style={{
            ...svgTextStyle(11, 600),
            "paint-order": "stroke",
            stroke: "var(--color-paper)",
            "stroke-width": "3.5px",
            "stroke-linejoin": "round",
          }}
        >
          {p.label}
        </text>
      </Show>
    </g>
  )
}
