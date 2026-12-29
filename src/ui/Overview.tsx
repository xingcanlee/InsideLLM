import { moeName, denseName, inLoop } from "../domain/model"
import { accents, color, LayerGlyph } from "./LayerGlyphs"
import { createMemo, For } from "solid-js"
import type { View } from "../controller"
import { range, type Layer } from "../domain/model"
import { describeLayer } from "../domain/overview"
import type { Panorama, Tile } from "../domain/panorama"
import { Target, Wire } from "./Glyphs"
import { Embedding, Output } from "./Terminals"

type Preview = (l: Layer, node: SVGGElement | null) => void
function DraftBranch(p: MapView & { x: number; y: number }) {
  const m = p.ctx.m,
    { x, y } = p
  const start = p.layout.stacked ? 91 : 122,
    end = p.layout.stacked ? 311 : 447,
    step = (end - start) / m.draft.length
  return (
    <g transform={`translate(${x} ${y})`}>
      <Target
        name="DSpark 隐状态抽取"
        hint="查看 DS0 主干隐状态抽取"
        action={() => p.c.jump(m.draft[0], "taps")}
      >
        <path class="tileOutline" fill="var(--wash)" stroke="var(--mark)" d="M-48 -20H48V20H-48Z" />
        <text class="mid" y="5" fill="var(--accent)">
          DSpark
        </text>
      </Target>
      <text x="-48" y="41" class="note">
        层输入
      </text>
      <text x="18" y="41" class="note">
        {m.spark!.targets.map((i) => "L" + i).join(" / ")}
      </text>
      {m.draft.map((l, i) => {
        const dx = start + i * step,
          t = describeLayer(m, l)
        return (
          <g
            transform={`translate(${dx} 0)`}
            opacity={p.c.highlight() === "全部" || t.tags.includes(p.c.highlight()) ? 1 : 0.25}
          >
            <Wire dashed d={`M${i ? 33 - step : 48 - dx} 0H-26`} />
            <Target
              name={t.name}
              hint={t.summary}
              action={(node) => p.activate(l, node)}
              preview={(node) => p.preview(l, node)}
              tone={p.current === l || p.pinned === l ? "draft inspected" : "draft"}
            >
              <path
                class="tileOutline"
                d="M-31 -18H20L32 0L20 18H-31L-21 0Z"
                fill="var(--wash)"
                stroke="var(--mark)"
              />
              <text class="mid" x="2" y="5" fill="var(--accent)">
                {t.name}
              </text>
            </Target>
          </g>
        )
      })}
      <g transform={`translate(${end} 0)`}>
        <Wire dashed d={`M${33 - step} 0H-29`} />
        <Target
          name="Markov 采样"
          hint="查看末级 Draft 阶段的采样与置信度"
          action={() => p.c.jump(m.draft.at(-1)!, "head")}
        >
          <rect class="hotspot" x="-32" y="-14" width="64" height="48" rx="5" />
          {range(3).map((i) => (
            <>
              <circle
                cx={-17 + i * 17}
                cy="0"
                r="6"
                fill={i === 2 ? "var(--accent)" : "var(--pale)"}
                stroke="var(--mark)"
              />
              {i < 2 && <path d={`M${-11 + i * 17} 0h5`} stroke="var(--accent)" />}
            </>
          ))}
          <text class="mid" y="28">
            Markov
          </text>
        </Target>
      </g>
    </g>
  )
}
type MapView = View & {
  layout: Panorama
  preview: Preview
  activate: (l: Layer, node: SVGGElement) => void
  current?: Layer
  pinned?: Layer
}
export function LayerTile(
  p: View & {
    tile: Tile
    mixed: boolean
    relations: Map<number, string>
    current?: Layer
    pinned?: Layer
    preview?: Preview
    activate: MapView["activate"]
    narrowSharing: boolean
    selectable?: boolean
  },
) {
  const { x, y, w, h, l } = p.tile,
    t = describeLayer(p.ctx.m, l)
  const trace = () => {
    const focus = p.current
    if (p.pinned === l) return "pinned"
    if (!focus || focus.draft) return
    if (focus === l) return "focus"
    return p.relations.get(l.index)
  }
  const match = () => p.c.highlight() === "全部" || t.tags.includes(p.c.highlight())
  const selected = () => p.c.highlight() !== "全部" && match()
  const { sharing: s, action } = t
  const memory = l.memory ? "Engram" : l.ple ? "PLE" : ""
  const title = s.reuseKV && s.reuseTopK ? memory : action || memory || (p.mixed ? l.attention : "")
  const dual = !!action && !!memory && title !== memory
  const narrow = !!title && s.indexed && p.narrowSharing
  const tint = s.publishes
    ? accents.生成候选池
    : s.producer
      ? accents["计算 KV"]
      : (accents[title] ?? color(l.attention))
  // Narrow tiles give the action its own line below the layer number and glyph.
  const reserved =
    narrow || (p.narrowSharing && s.indexed) ? 62 : s.producer ? 100 : action ? 88 : memory ? 62 : 56
  const glyphScale = Math.min((w - reserved) / 58, (h - (narrow ? 24 : 11)) / 27, 1.2)
  const gx = w - 58 * glyphScale - 7
  const textX = gx / 2
  const gy = (h - (narrow ? 16 : 0)) / 2 - (p.ctx.m.streams > 1 ? 13 : 10) * glyphScale
  return (
    <g
      data-layer={t.name}
      onDblClick={p.selectable ? () => p.c.jump(l) : undefined}
      data-trace={trace()}
      data-role={action || l.attention}
      data-highlight={selected() ? "yes" : undefined}
      transform={`translate(${x - w / 2} ${y - h / 2})`}
      opacity={trace() ? 1 : !match() ? 0.2 : p.relations.size ? (p.selectable ? 0.72 : 0.38) : 1}
    >
      <Target
        name={t.name}
        hint={[
          memory,
          l.attention,
          action,
          l.experts ? moeName(p.ctx.m) : "Dense",
          t.secondary !== action ? t.secondary : "",
          p.selectable ? "单击预览，双击进入层图" : "",
        ]
          .filter(Boolean)
          .join(" ")}
        preview={p.preview ? (node) => p.preview?.(l, node) : undefined}
        selected={p.selectable ? p.current === l : undefined}
        action={(node) => p.activate(l, node)}
      >
        <rect
          class="tileOutline"
          width={w}
          height={h}
          rx="6"
          fill={
            (p.selectable && p.current === l) || p.pinned === l || trace() === "focus" || selected()
              ? "var(--color-tile-focus)"
              : s.localIndex
                ? s.reselect
                  ? "var(--color-mech-draft-wash)"
                  : s.publishes
                    ? "var(--color-mech-pool-wash)"
                    : "var(--color-mech-attn-wash)"
                : memory
                  ? "var(--color-mech-engram-wash)"
                  : "var(--color-tile-bg)"
          }
          stroke={
            selected()
              ? "var(--color-primary)"
              : trace() === "index"
                ? "var(--color-mech-draft-mark)"
                : trace() === "candidate"
                  ? "var(--color-mech-pool)"
                  : trace() === "consumer"
                    ? "var(--color-mech-attn-pale)"
                    : trace()
                      ? "var(--color-mech-attn-mark)"
                      : s.localIndex || memory
                        ? tint
                        : "var(--color-tile-border)"
          }
          stroke-opacity={trace() || selected() ? 1 : s.localIndex || memory ? 0.42 : 1}
          stroke-width={selected() || trace() ? 1.85 : 1}
        />
        <text
          class="layerNumber"
          x={dual && !narrow ? textX - 25 : textX}
          y={dual && narrow ? 16 : h / 2 + (title ? -4 : 5)}
          fill={
            trace() === "focus" || trace() === "pinned" || selected()
              ? "var(--color-primary)"
              : s.localIndex || memory
                ? tint
                : "var(--color-ink)"
          }
        >
          {t.name}
        </text>
        {title && (
          <text
            class="mid"
            x={narrow ? w / 2 : textX}
            y={narrow ? h - 5 : h / 2 + 13.5}
            fill={s.reuseTopK ? "var(--color-mech-reuse)" : tint}
            style={{ "font-size": title.length > 5 ? "11.5px" : "12px" }}
          >
            {title}
          </text>
        )}
        {dual && (
          <text
            class="mid"
            fill={accents[memory]}
            x={narrow ? textX : textX + 17}
            y={narrow ? 33 : h / 2 - 4}
            style={{ "font-size": "11.5px" }}
          >
            {memory}
          </text>
        )}
        <g transform={`translate(${gx} ${gy}) scale(${glyphScale})`}>
          <LayerGlyph l={l} m={p.ctx.m} />
        </g>
      </Target>
    </g>
  )
}

function CedHeading(p: MapView & { band: Panorama["bands"][number] }) {
  const { heading, y, lines } = p.band
  if (!heading) return null
  const { compact, width, left } = p.layout
  const headingWidth = compact ? (heading.decoder ? 108 : 132) : 164
  const x = compact ? (heading.decoder ? left : width - headingWidth - 26) : 10
  const baseline = heading.decoder ? y - (compact ? 70 : lines[0][0].h / 2 + 22) : 28
  const active = () => p.c.highlight() === heading.name
  return (
    <g class="csa" transform={`translate(${x} ${baseline})`}>
      <Target
        name={heading.name}
        hint={`高亮 ${heading.span}`}
        selected={active()}
        action={() => p.c.setHighlight(active() ? "全部" : heading.name)}
      >
        <rect class="hotspot" x="-4" y="-20" width={headingWidth + 8} height="28" />
        <text class="sectionTitle" fill={active() ? "var(--color-primary)" : "var(--color-ink)"}>
          {heading.name}
        </text>
        <text class="note" x={headingWidth} text-anchor="end">
          {heading.span}
        </text>
      </Target>
      {heading.decoder && (
        <text class="note" x={compact ? width - x - 26 : left - x} text-anchor={compact ? "end" : "start"}>
          L{heading.first - 1} 输出 → L{heading.first} 共享全局 KV
        </text>
      )}
    </g>
  )
}

function BandTitle(p: MapView & { band: Panorama["bands"][number] }) {
  const { first: l, kinds, y, last } = p.band,
    m = p.ctx.m
  const ffn = l.experts
    ? (l.hash ? "Hash MoE" : moeName(m)) + " " + l.top + (l.shared ? "+" + l.shared : "")
    : denseName(m)
  const detail = inLoop(m, l)
    ? `循环 ${m.loop!.cycles} 轮`
    : kinds.length > 1
      ? ""
      : l.ratio
        ? l.attention === "CSA2"
          ? l.ratio === 1
            ? "1:1 不压缩"
            : `${l.ratio}:1 压缩`
          : `${l.ratio}:1`
        : l.attention === "MSA"
          ? `${m.budget} blocks`
          : l.attention === "GQA"
            ? `${m.heads} Q / ${m.kvHeads} KV`
            : l.attention === "SWA"
              ? `窗口 ${m.window}`
              : ""
  const title = kinds.join(" / "),
    span = l === last ? "L" + l.index : `L${l.index} - L${last.index}`
  const spec = [detail, ffn].filter(Boolean).join(" · ")
  const showSpan = p.band.heading?.last !== last.index
  const titleX = m.flash ? p.layout.left : 25
  return p.layout.compact ? (
    <g transform={`translate(${titleX} ${y - 42})`}>
      <text class="sectionTitle" fill={color(l.attention)}>
        {title}
      </text>
      <text
        class="note"
        x={p.layout.width - titleX - 26}
        style={{ "text-anchor": "end", "font-size": "13px" }}
      >
        {showSpan ? `${spec} / ${span}` : spec}
      </text>
    </g>
  ) : (
    <g transform={`translate(10 ${y})`}>
      <text class="sectionTitle" y="-6" fill={color(l.attention)}>
        {title}
      </text>
      {showSpan && (
        <text x="164" y="-6" class="note" text-anchor="end" style={{ "font-size": "12px" }}>
          {span}
        </text>
      )}
      <text y="14" class="note" style={{ "font-size": "13px" }}>
        {spec}
      </text>
    </g>
  )
}

function DraftLink(p: MapView) {
  const g = p.layout,
    bus = g.tail - 37,
    x = g.draftX,
    rail = g.width - 5
  const points = g.taps.map((t) => (t.y === g.last ? t.x : rail))
  const bend = g.stacked ? rail : x
  return (
    <g class="draft">
      {g.taps.map((t) => {
        const end = t.y === g.last ? bus : t.y + g.tiles[t.index].h / 2 + 5
        return (
          <>
            <path
              data-tap={t.index}
              class="tap"
              d={`M${t.x} ${t.y}V${end}${end === bus ? "" : "H" + rail}`}
            />
            <circle
              cx={t.x}
              cy={t.y}
              r="3"
              fill="var(--color-mech-draft-mark)"
              stroke="var(--color-paper)"
              stroke-width=".7"
            />
          </>
        )
      })}
      {g.taps.some((t) => t.y !== g.last) && (
        <path
          class="tap"
          d={`M${rail} ${Math.min(...g.taps.map((t) => t.y)) + g.tiles[0].h / 2 + 5}V${bus}`}
        />
      )}
      <path class="tap" d={`M${Math.min(bend, ...points)} ${bus}H${Math.max(bend, ...points)}`} />
      <path class="tap" d={`M${bend} ${bus}V${g.stageY - 37}H${x}V${g.stageY - 22}`} marker-end="url(#arr)" />
      <DraftBranch {...p} x={x} y={g.stageY} />
    </g>
  )
}

// Use gaps above the tiles for dependency traces. Shared sources on earlier
// rows use a separate lane to the left of the execution path.
function Traces(p: MapView) {
  const g = p.layout
  const sources = () =>
    g.dependencies.filter((d) => p.current && !p.current.draft && d.to === p.current.index)
  return (
    <g pointer-events="none" fill="none" stroke-width="1.7" stroke-linejoin="round">
      <For each={sources()}>
        {(d) => {
          const a = g.tiles[d.from],
            b = g.tiles[d.to]
          const color =
            d.kind === "kv"
              ? "var(--color-mech-attn-mark)"
              : d.kind === "candidate"
                ? "var(--color-mech-pool)"
                : "var(--color-mech-draft-mark)"
          const start = a.y - a.h / 2,
            end = b.y - b.h / 2,
            offset = d.kind === "kv" ? -12 : 12
          const lane = g.left - (d.kind === "kv" ? 22 : 14)
          const ax = a.x + offset,
            bx = b.x + offset
          const h = d.kind === "kv" ? 4 : 12
          const path =
            a.y === b.y
              ? `M${ax} ${start}v-${h}H${bx}V${end}`
              : `M${ax} ${start}v-${h}H${lane}V${end - h}H${bx}V${end}`
          return (
            <g data-dependency={d.kind} stroke={color}>
              <path
                d={path}
                stroke="var(--color-paper)"
                stroke-width="4.2"
                stroke-linecap="round"
                stroke-linejoin="round"
              />
              <path
                d={path}
                stroke-dasharray={d.kind === "kv" ? undefined : "4 3"}
                stroke-linecap="round"
                stroke-linejoin="round"
              />
              <circle
                cx={ax}
                cy={start}
                r="2.2"
                fill={color}
                stroke="var(--color-paper)"
                stroke-width="0.9"
              />
              <path d={`M${bx - 3.2} ${end - 4.2}l3.2 4.2 3.2 -4.2`} stroke-linecap="round" />
            </g>
          )
        }}
      </For>
    </g>
  )
}

export function ModelFigure(p: MapView) {
  const g = p.layout
  const relations = createMemo(() => {
    const current = p.current,
      related = new Map<number, string>()
    if (!current || current.draft) return related
    for (const d of g.dependencies) {
      if (d.from === current.index) related.set(d.to, "consumer")
      if (d.to === current.index && !related.has(d.from)) related.set(d.from, d.kind)
    }
    return related
  })
  return (
    <>
      <Embedding x={g.left + 21} />
      <g fill="none" stroke="var(--color-wire-edge)" stroke-width="1.2">
        {g.paths.map((e) => (
          <path data-flow={e.from + "-" + e.to} d={e.d} marker-end="url(#arr)" />
        ))}
      </g>
      {g.bands.map((b) => (
        <g>
          <CedHeading {...p} band={b} />
          <BandTitle {...p} band={b} />
          {b.lines.map((row) => (
            <g data-band={row[0].l.index}>
              {row.map((tile) => (
                <LayerTile
                  {...p}
                  narrowSharing={g.narrowSharing}
                  relations={relations()}
                  tile={tile}
                  mixed={b.kinds.length > 1}
                />
              ))}
            </g>
          ))}
        </g>
      ))}
      <Output x={g.out} y={g.tail} hy4={!!p.ctx.m.hy4} attnRes={!!p.ctx.m.kimi} />
      {p.ctx.m.draft.length > 0 && <DraftLink {...p} />}
      <Traces {...p} />
    </>
  )
}
