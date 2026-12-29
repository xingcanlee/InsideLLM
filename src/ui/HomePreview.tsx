import { createEffect, createMemo, createSignal, For, Show } from "solid-js"
import type { Controller } from "../controller"
import { contextLabel, entries, type Entry } from "../domain/catalog"
import { label, range, type Model } from "../domain/model"
import { parameters } from "../domain/parameters"
import { button, cn, primaryButton } from "./styles"
import { isSpecialResidual, linearAttentions } from "./tokens"

export const maxLayers = Math.max(...entries.map((e) => e.m.layers.length))
const maxDraft = Math.max(...entries.map((e) => e.m.draft.length))
const barcodeSlots = maxLayers + (maxDraft > 0 ? maxDraft + 2 : 0)

export const paramsById = new Map(entries.map((e) => [e.m.id, parameters(e.m)]))

export function formatWeight(n: number | null) {
  if (n === null) return "—"
  return Number((n / 1e9).toPrecision(4)) + " B"
}

export function showcaseLayer(m: Model) {
  const withMemory = m.layers.find((l) => l.memory || l.ple)
  if (withMemory) return withMemory
  if (m.loop) return m.layers[m.loop.start]
  const moeAttn = m.layers.find((l) => l.experts > 0 && !linearAttentions.has(l.attention))
  if (moeAttn) return moeAttn
  const globalAttn = m.layers.find((l) => !linearAttentions.has(l.attention))
  return globalAttn ?? m.layers[0]
}

export function LayerBarcode(p: { e: Entry }) {
  return (
    <svg
      class="block h-5 w-full"
      viewBox={`0 0 ${barcodeSlots * 4} 28`}
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <Show when={p.e.m.loop}>
        {(loop) => (
          <>
            <rect
              x={loop().start * 4 - 0.5}
              y="4"
              width={loop().length * 4}
              height="20"
              fill="var(--color-mech-attn-wash)"
            />
            <line
              x1={loop().start * 4}
              y1="4.5"
              x2={(loop().start + loop().length) * 4 - 1}
              y2="4.5"
              stroke="var(--color-mech-attn-mark)"
              stroke-width="1.25"
              vector-effect="non-scaling-stroke"
            />
          </>
        )}
      </Show>
      <line
        x1="0"
        y1="24.5"
        x2={maxLayers * 4}
        y2="24.5"
        stroke="var(--color-line-strong)"
        stroke-opacity="0.55"
        stroke-width="1"
        vector-effect="non-scaling-stroke"
      />
      <For each={p.e.m.layers}>
        {(l) => (
          <g transform={`translate(${l.index * 4} 0)`}>
            <rect
              y={linearAttentions.has(l.attention) ? 14 : 8}
              width="3"
              height={linearAttentions.has(l.attention) ? 10 : 16}
              fill={linearAttentions.has(l.attention) ? "var(--color-mech-linear)" : "var(--color-mech-attn)"}
            />
            <Show when={l.memory || l.ple}>
              <rect y="2" width="3" height="4" fill="var(--color-mech-engram)" />
            </Show>
          </g>
        )}
      </For>
      <For each={p.e.m.draft}>
        {(d) => (
          <rect
            x={(p.e.m.layers.length + 2 + d.index) * 4}
            y="11"
            width="3"
            height="13"
            fill="var(--color-mech-draft)"
          />
        )}
      </For>
    </svg>
  )
}

function layerBreakdown(m: Model) {
  const counts = new Map<string, number>()
  for (const l of m.layers) counts.set(l.attention, (counts.get(l.attention) ?? 0) + 1)
  const items: { text: string; dot: string }[] = []
  for (const [kind, count] of counts) {
    items.push({
      text: `${count} ${kind}`,
      dot: linearAttentions.has(kind) ? "bg-mech-linear" : "bg-mech-attn",
    })
  }
  const engramCount = m.layers.filter((l) => l.memory).length
  if (engramCount) items.push({ text: `${engramCount} Engram`, dot: "bg-mech-engram" })
  const pleCount = m.layers.filter((l) => l.ple).length
  if (pleCount) items.push({ text: `${pleCount} PLE`, dot: "bg-mech-engram" })
  if (m.draft.length) items.push({ text: `${m.draft.length} DSpark`, dot: "bg-mech-draft" })
  return items
}

type SpanGroup = { src: number; maxEnd: number; consumers: number[] }

function groupSpans(m: Model, pick: (l: Model["layers"][number]) => number | null): SpanGroup[] {
  const map = new Map<number, SpanGroup>()
  for (const l of m.layers) {
    const src = pick(l)
    if (src === null || src === l.index) continue
    const existing = map.get(src)
    if (existing) {
      if (l.index > existing.maxEnd) existing.maxEnd = l.index
      existing.consumers.push(l.index)
    } else {
      map.set(src, { src, maxEnd: l.index, consumers: [l.index] })
    }
  }
  return [...map.values()]
}

function SparsityStamp(p: { total: number | null; active: number | null; isMoE: boolean }) {
  const lit = () => {
    if (p.total === null || p.active === null || p.total <= 0) return 0
    return Math.max(1, Math.min(40, Math.round((p.active / p.total) * 40)))
  }
  return (
    <svg width="38" height="14" viewBox="0 0 38 14" class="shrink-0" aria-hidden="true">
      <For each={range(40)}>
        {(i) => {
          const col = i % 10
          const row = Math.floor(i / 10)
          return (
            <rect
              x={col * 3.8 + 0.4}
              y={row * 3.6 + 0.3}
              width="2.6"
              height="2.6"
              rx="0.4"
              fill={
                i < lit()
                  ? p.isMoE
                    ? "var(--color-mech-moe)"
                    : "var(--color-mech-attn)"
                  : "var(--color-line-strong)"
              }
              fill-opacity={i < lit() ? 1 : 0.45}
            />
          )
        }}
      </For>
    </svg>
  )
}

function ArchitectureBlueprint(p: {
  e: Entry
  scrubIdx: number | null
  onScrub: (idx: number | null) => void
  onSelect: (idx: number) => void
}) {
  let svgEl!: SVGSVGElement
  const m = () => p.e.m
  const n = () => m().layers.length
  const hasDraft = () => m().draft.length > 0
  const xStart = 12
  const xEnd = () => (hasDraft() ? 286 : 328)
  const dx = () => (xEnd() - xStart) / n()
  const cx = (i: number) => xStart + (i + 0.5) * dx()
  const bw = () => Math.max(1.5, Math.min(6, dx() * 0.68))

  const kvSpans = createMemo(() => groupSpans(m(), (l) => l.kv))
  const selSpans = createMemo(() => groupSpans(m(), (l) => l.selection))

  const highlightedSources = createMemo(() => {
    const idx = p.scrubIdx
    const set = new Set<number>()
    if (idx === null) return set
    set.add(idx)
    const l = m().layers[idx]
    if (l.kv !== null && l.kv !== l.index) set.add(l.kv)
    if (l.selection !== null && l.selection !== l.index) set.add(l.selection)
    return set
  })

  const attnResBlocks = createMemo(() => {
    const block = m().kimi?.block
    if (!block) return []
    const count = Math.ceil(n() / block)
    return range(count).map((b) => ({
      start: b * block,
      end: Math.min(n() - 1, (b + 1) * block - 1),
    }))
  })

  const floorLabel = createMemo(() => {
    const model = m()
    if (model.loop) return `Loop ×${model.loop.cycles}`
    if (model.kimi) return `AttnRes · ${model.kimi.block}L`
    if (model.streams > 1) return `${model.streams}× ${p.e.residual}`
    return "Residual"
  })

  const kvArchPath = (s: SpanGroup, endOverride?: number) => {
    const end = endOverride ?? s.maxEnd
    const x1 = cx(s.src)
    const x2 = cx(end)
    const spanFrac = Math.abs(end - s.src) / Math.max(1, n() - 1)
    const apexY = 46 - Math.min(1, spanFrac) * 24
    const qy = 2 * apexY - 62
    return `M ${x1} 62 Q ${(x1 + x2) / 2} ${qy} ${x2} 62`
  }

  const selArchPath = (s: SpanGroup, endOverride?: number) => {
    const end = endOverride ?? s.maxEnd
    const x1 = cx(s.src)
    const x2 = cx(end)
    const spanFrac = Math.abs(end - s.src) / Math.max(1, n() - 1)
    const apexY = 50 - Math.min(1, spanFrac) * 14
    const qy = 2 * apexY - 62
    return `M ${x1} 62 Q ${(x1 + x2) / 2} ${qy} ${x2} 62`
  }

  function pointerToIndex(ev: PointerEvent | MouseEvent) {
    const rect = svgEl.getBoundingClientRect()
    if (!rect.width) return 0
    const svgX = ((ev.clientX - rect.left) / rect.width) * 340
    const raw = Math.floor((svgX - xStart) / dx())
    return Math.max(0, Math.min(n() - 1, raw))
  }

  function spanActive(s: SpanGroup) {
    const idx = p.scrubIdx
    return idx !== null && (idx === s.src || s.consumers.includes(idx))
  }

  const kvKeySet = createMemo(() => new Set(kvSpans().map((s) => `${s.src}:${s.maxEnd}`)))

  return (
    <svg
      ref={svgEl}
      viewBox="0 0 340 154"
      class="block h-auto w-full cursor-crosshair select-none"
      aria-label={`${p.e.label} 架构纵览图`}
      onPointerMove={(ev) => p.onScrub(pointerToIndex(ev))}
      onPointerLeave={() => p.onScrub(null)}
      onClick={() => {
        const idx = p.scrubIdx
        p.onSelect(idx !== null ? idx : showcaseLayer(m()).index)
      }}
    >
      {/* Loop return band & sweeping return arrow */}
      <Show when={m().loop}>
        {(loop) => {
          const x1 = cx(loop().start)
          const x2 = cx(loop().start + loop().length - 1)
          const mid = (x1 + x2) / 2
          return (
            <g>
              <rect
                x={x1 - bw() / 2 - 1.5}
                y="24"
                width={x2 - x1 + bw() + 3}
                height="70"
                fill="var(--color-mech-attn-wash)"
              />
              <path
                d={`M ${x2} 60 C ${x2} 18 ${x1} 18 ${x1} 54`}
                fill="none"
                stroke="var(--color-mech-attn)"
                stroke-width="1.4"
                stroke-linecap="round"
              />
              <path
                d={`M ${x1 - 3.2} 50 L ${x1} 56.5 L ${x1 + 3.2} 50`}
                fill="none"
                stroke="var(--color-mech-attn)"
                stroke-width="1.35"
                stroke-linecap="round"
                stroke-linejoin="round"
              />
              <text
                x={mid}
                y="16"
                text-anchor="middle"
                fill="var(--color-mech-attn)"
                font-family="var(--font-mono)"
                font-size="10"
                font-weight="600"
                style={{ "paint-order": "stroke", stroke: "var(--color-paper)", "stroke-width": "3px" }}
              >
                ×{loop().cycles}
              </text>
            </g>
          )
        }}
      </Show>

      {/* AttnRes block brackets in upper canopy */}
      <For each={attnResBlocks()}>
        {(b) => (
          <path
            d={`M ${cx(b.start) - 0.5} 55 V 47 H ${cx(b.end) + 0.5} V 55`}
            fill="none"
            stroke="var(--color-mech-mhc-mark)"
            stroke-opacity="0.55"
            stroke-width="1"
            stroke-linecap="round"
            stroke-linejoin="round"
          />
        )}
      </For>

      {/* KV-reuse arcs */}
      <For each={kvSpans()}>
        {(s) => {
          const active = () => spanActive(s)
          const end = () => (p.scrubIdx !== null && s.consumers.includes(p.scrubIdx) ? p.scrubIdx : s.maxEnd)
          return (
            <path
              d={kvArchPath(s, active() ? end() : s.maxEnd)}
              fill="none"
              stroke={active() ? "var(--color-mech-attn)" : "var(--color-mech-attn-mark)"}
              stroke-opacity={active() ? 0.95 : p.scrubIdx !== null ? 0.14 : 0.34}
              stroke-width={active() ? 1.75 : 1.05}
              stroke-linecap="round"
            />
          )
        }}
      </For>

      {/* Index / selection sharing arcs */}
      <For each={selSpans()}>
        {(s) => {
          const active = () => spanActive(s)
          const overlaps = () => kvKeySet().has(`${s.src}:${s.maxEnd}`)
          const end = () => (p.scrubIdx !== null && s.consumers.includes(p.scrubIdx) ? p.scrubIdx : s.maxEnd)
          return (
            <path
              d={selArchPath(s, active() ? end() : s.maxEnd)}
              fill="none"
              stroke={active() ? "var(--color-mech-attn)" : "var(--color-mech-attn-mark)"}
              stroke-dasharray={overlaps() && !active() ? "2 2" : undefined}
              stroke-opacity={active() ? 0.95 : p.scrubIdx !== null ? 0.14 : 0.38}
              stroke-width={active() ? 1.65 : 1}
              stroke-linecap="round"
            />
          )
        }}
      </For>

      {/* Engram / PLE conditional memory pins */}
      <For each={m().layers.filter((l) => l.memory || l.ple)}>
        {(l) => {
          const x = cx(l.index)
          const isHot = () => p.scrubIdx === l.index
          return (
            <g>
              <line
                x1={x}
                y1="61"
                x2={x}
                y2="32"
                stroke="var(--color-mech-engram)"
                stroke-width={isHot() ? 1.45 : 1}
                stroke-opacity={p.scrubIdx !== null && !isHot() ? 0.45 : 0.9}
              />
              <polygon
                points={`${x},${isHot() ? 23.5 : 25} ${x + (isHot() ? 4 : 3)},28 ${x},${isHot() ? 32.5 : 31} ${x - (isHot() ? 4 : 3)},28`}
                fill="var(--color-mech-engram)"
              />
            </g>
          )
        }}
      </For>

      {/* Spine baseline */}
      <line
        x1={xStart}
        y1="94.5"
        x2={xEnd()}
        y2="94.5"
        stroke="var(--color-line-strong)"
        stroke-opacity="0.55"
        stroke-width="1"
      />

      {/* Backbone attention spine + FFN MoE/Dense depth strip */}
      <For each={m().layers}>
        {(l) => {
          const linear = linearAttentions.has(l.attention)
          const x = cx(l.index) - bw() / 2
          const dim = () => p.scrubIdx !== null && !highlightedSources().has(l.index)
          return (
            <g opacity={dim() ? 0.35 : 1}>
              <rect
                x={x}
                y={linear ? 75 : 66}
                width={bw()}
                height={linear ? 19 : 28}
                fill={linear ? "var(--color-mech-linear)" : "var(--color-mech-attn)"}
              />
              <rect
                x={x}
                y="98"
                width={bw()}
                height={l.experts > 0 ? 7 : 3}
                fill={l.experts > 0 ? "var(--color-mech-moe)" : "var(--color-line-strong)"}
                opacity={l.experts > 0 ? 0.72 : 0.45}
              />
            </g>
          )
        }}
      </For>

      {/* DSpark draft branch taps */}
      <Show when={hasDraft()}>
        <g>
          <For each={m().spark?.targets ?? [n() - 1]}>
            {(t) => (
              <path
                d={`M ${cx(t)} 94 C ${cx(t)} 110 294 110 303 94`}
                fill="none"
                stroke="var(--color-mech-draft)"
                stroke-width="1.1"
                stroke-opacity="0.72"
                stroke-linecap="round"
              />
            )}
          </For>
          <For each={m().draft}>
            {(d) => (
              <rect x={300 + d.index * 10} y="70" width="6" height="24" fill="var(--color-mech-draft)" />
            )}
          </For>
          <text
            x="313"
            y="148"
            text-anchor="middle"
            fill="var(--color-mech-draft)"
            font-family="var(--font-mono)"
            font-size="10"
          >
            DS
          </text>
        </g>
      </Show>

      {/* Residual stream highway */}
      <Show
        when={m().streams > 1}
        fallback={
          <g>
            <line
              x1={xStart}
              y1="126"
              x2={xEnd()}
              y2="126"
              stroke={m().kimi ? "var(--color-mech-mhc)" : "var(--color-line-strong)"}
              stroke-opacity={m().kimi ? 0.7 : 0.9}
              stroke-width="1.2"
            />
            <For each={attnResBlocks()}>
              {(b) => {
                const x = cx(b.end)
                return (
                  <polygon
                    points={`${x},122.5 ${x + 3},126 ${x},129.5 ${x - 3},126`}
                    fill="var(--color-mech-mhc)"
                  />
                )
              }}
            </For>
          </g>
        }
      >
        <For each={range(m().streams)}>
          {(s) => {
            const y = 126 + (s - (m().streams - 1) / 2) * 3.5
            return (
              <line
                x1={xStart}
                y1={y}
                x2={xEnd()}
                y2={y}
                stroke="var(--color-mech-mhc)"
                stroke-opacity="0.65"
                stroke-width="1.1"
              />
            )
          }}
        </For>
      </Show>

      {/* Active layer scrubbing caliper */}
      <Show when={p.scrubIdx !== null}>
        <line
          x1={cx(p.scrubIdx!)}
          y1="20"
          x2={cx(p.scrubIdx!)}
          y2="136"
          stroke="var(--color-primary)"
          stroke-width="1"
          stroke-dasharray="2 2"
          pointer-events="none"
        />
      </Show>

      {/* Quiet floor scale labels */}
      <text x={xStart} y="148" fill="var(--color-soft)" font-family="var(--font-mono)" font-size="10">
        L0
      </text>
      <text
        x={(xStart + xEnd()) / 2}
        y="148"
        text-anchor="middle"
        fill="var(--color-soft)"
        font-family="var(--font-mono)"
        font-size="10"
      >
        {floorLabel()}
      </text>
      <text
        x={xEnd()}
        y="148"
        text-anchor="end"
        fill="var(--color-soft)"
        font-family="var(--font-mono)"
        font-size="10"
      >
        L{n() - 1}
      </text>
    </svg>
  )
}

export function HomePreview(p: { e: Entry; c: Controller }) {
  const [scrubIdx, setScrubIdx] = createSignal<number | null>(null)
  createEffect(
    () => p.e.m.id,
    () => {
      setScrubIdx(null)
    },
  )

  const m = () => p.e.m
  const weights = createMemo(() => paramsById.get(m().id)!)
  const defaultLayer = createMemo(() => showcaseLayer(m()))
  const activeLayer = createMemo(() => {
    const idx = scrubIdx()
    return idx !== null ? (m().layers[idx] ?? defaultLayer()) : defaultLayer()
  })
  const breakdown = createMemo(() => layerBreakdown(m()))
  const moeLayer = createMemo(() => m().layers.find((l) => l.experts > 0))
  const isMoE = createMemo(
    () => weights().total !== null && weights().active !== null && weights().active! < weights().total!,
  )

  const scrubSummary = createMemo(() => {
    const idx = scrubIdx()
    if (idx === null) return ""
    const l = m().layers[idx]
    if (!l) return ""
    const parts = [`L${l.index} · ${l.attention}`]
    if (l.memory) parts.push("Engram")
    if (l.ple) parts.push("PLE")
    if (l.kv !== null && l.kv !== l.index) parts.push(`复用 L${l.kv} KV`)
    else if (l.selection !== null && l.selection !== l.index) parts.push(`复用 L${l.selection} Top-K`)
    else parts.push(l.experts > 0 ? "MoE" : "Dense")
    return parts.join(" · ")
  })

  const mechanismNote = createMemo(() => {
    const model = m()
    const parts: string[] = [p.e.kinds.join(" / ")]
    if (isSpecialResidual(p.e.residual)) {
      parts.push(model.streams > 1 ? `${p.e.residual} ${model.streams} 路` : p.e.residual)
    }
    if (model.loop) {
      const end = model.loop.start + model.loop.length - 1
      parts.push(`Loop L${model.loop.start}–L${end} ×${model.loop.cycles}`)
    }
    if (model.flash) parts.push("CED")
    if (model.hy4?.flash) parts.push("IndexPool")
    if (p.e.mechanisms.includes("IndexShare")) parts.push("IndexShare")
    if (model.layers.some((l) => l.memory)) parts.push("Engram")
    if (model.layers.some((l) => l.ple)) parts.push("PLE")
    return parts.join(" · ")
  })

  const feedNote = createMemo(() => {
    const moe = moeLayer()
    if (!moe) return p.e.feed
    const shared = moe.shared ? ` · 共享 ${moe.shared}` : ""
    return `${p.e.feed} · top-${moe.top}/${moe.experts}${shared}`
  })

  return (
    <aside
      aria-label="模型架构预览"
      class="hidden xl:sticky xl:top-6 xl:block xl:w-[384px] xl:shrink-0 xl:self-start"
    >
      <div class="scroll-surface max-h-[calc(100dvh-3rem)] overflow-y-auto overscroll-contain rounded-lg border border-line bg-paper p-5">
        <div class="flex items-center justify-between gap-2 text-caption text-soft">
          <span>{p.e.family}</span>
          <Show when={p.e.quant}>
            <span class="font-mono">{p.e.quant}</span>
          </Show>
        </div>
        <h2 class="mt-0.5 text-heading font-semibold tracking-[-0.02em] wrap-anywhere text-ink">
          {p.e.label}
        </h2>

        <div class="mt-3">
          <ArchitectureBlueprint
            e={p.e}
            scrubIdx={scrubIdx()}
            onScrub={setScrubIdx}
            onSelect={(idx) => p.c.jump(m().layers[idx], undefined, m())}
          />
          <div class="mt-2 flex min-h-5 items-center justify-between gap-2 text-caption">
            <Show
              when={scrubIdx() !== null}
              fallback={
                <>
                  <div class="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-body">
                    <For each={breakdown()}>
                      {(item) => (
                        <span class="inline-flex items-center gap-1 whitespace-nowrap">
                          <span class={cn("size-1.5 shrink-0 rounded-full", item.dot)} aria-hidden="true" />
                          {item.text}
                        </span>
                      )}
                    </For>
                  </div>
                  <Show when={breakdown().length < 4}>
                    <span class="shrink-0 text-soft">悬停预览各层</span>
                  </Show>
                </>
              }
            >
              <span class="truncate font-mono text-ink">{scrubSummary()}</span>
              <span class="shrink-0 text-primary">点击进入 →</span>
            </Show>
          </div>
        </div>

        <dl class="mt-3.5 grid grid-cols-[44px_minmax(0,1fr)] gap-x-3 gap-y-2 border-t border-line-subtle pt-3.5 text-caption">
          <dt class="text-soft">参数</dt>
          <dd class="flex items-center justify-between gap-2 font-mono text-ink">
            <span class="min-w-0 truncate">
              {formatWeight(weights().total)}
              <Show when={isMoE()}>
                <span class="text-soft"> · 激活 {formatWeight(weights().active)}</span>
              </Show>
            </span>
            <SparsityStamp total={weights().total} active={weights().active} isMoE={isMoE()} />
          </dd>
          <dt class="text-soft">规格</dt>
          <dd class="font-mono text-body">
            {m().layers.length} 层 · d = {m().dim} · {contextLabel(m().context)}
            <Show when={m().loop}>
              <span class="text-soft"> · 等效 {p.e.executions} 层</span>
            </Show>
          </dd>
          <dt class="text-soft">机制</dt>
          <dd class="text-pretty text-body">{mechanismNote()}</dd>
          <dt class="text-soft">前馈</dt>
          <dd class="text-pretty text-body">{feedNote()}</dd>
        </dl>

        <div class="mt-4 grid gap-2">
          <button type="button" class={cn(primaryButton, "h-9 w-full")} onClick={() => p.c.overview(m())}>
            查看全景图
          </button>
          <div class="grid grid-cols-2 gap-2">
            <button
              type="button"
              class={cn(button, "h-8 w-full px-2")}
              onClick={() => p.c.jump(activeLayer(), undefined, m())}
            >
              进入 {label(activeLayer())} 层图
            </button>
            <button
              type="button"
              class={cn(button, "h-8 w-full px-2")}
              onClick={() => p.c.bindLab(m(), activeLayer().index)}
            >
              原理推演
            </button>
          </div>
        </div>
      </div>
    </aside>
  )
}
