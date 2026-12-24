import { RegionFigure } from "./RegionFigure"
import { inLoop } from "../domain/model"
import { regionLayout, regions, type Focus } from "../domain/regions"
import { LayerPreview, type Preview } from "./BackbonePreview"
import { createEffect, createMemo, createSignal, Show } from "solid-js"
import { DiagramCanvas } from "./DiagramCanvas"
import { LayerFigure, layerHeight, NarrowLayer, narrowHeight } from "./LayerFigure"
import { ModelFigure } from "./Overview"
import { Legend } from "./Legend"
import { overviewLayout } from "../domain/panorama"
import type { Layer } from "../domain/model"
import type { View } from "../controller"

export function Architecture(p: View & { overview: boolean }) {
  const { m } = p.ctx
  const [width, measure] = createSignal(innerWidth)
  const [tip, setTip] = createSignal<Preview>()
  const [pinned, setPinned] = createSignal<Preview>()
  let touch = false,
    dismiss: ReturnType<typeof setTimeout>
  const small = () => width() < 590
  const groups = p.overview ? regions(m) : []
  const grouped = groups.length > 0
  // The strip, the zoom extent and the scroll surface share one frame across selections.
  const regionHeight = createMemo(() =>
    Math.max(0, ...groups.map((g) => regionLayout(m, width(), g.start)!.height)),
  )
  const region = createMemo(() => (grouped ? regionLayout(m, width(), p.c.route.focus) : undefined))
  const map = createMemo(() => (p.overview && !region() ? overviewLayout(m, width()) : undefined))
  let board!: HTMLDivElement
  const selections = new Map<number, number>()
  let previous: Focus = null
  function pick(focus: Focus, reopen = false) {
    clearAll()
    const visible = region()
    if (visible?.active) selections.set(visible.active.start, visible.index)
    if (visible && focus === "all") previous = p.c.route.focus
    if (reopen && typeof focus === "number") focus = selections.get(focus) ?? focus
    const source = document.activeElement
    const key = source?.closest("[data-region]")?.getAttribute("data-region")
    const fromLayer = source?.closest("[data-layer]")
    if ((visible && focus === "all") || (!visible && focus !== "all"))
      board.querySelector(".canvasViewport")?.scrollTo(0, 0)
    p.c.update({ focus })
    if (key || fromLayer)
      requestAnimationFrame(() => {
        const target = key ? `[data-region="${key}"]` : `[data-layer="L${focus}"]`
        board.querySelector<SVGGElement>(target + " .target")?.focus({ preventScroll: true })
      })
  }
  const toolbar = () =>
    grouped ? (
      <div class="flex shrink-0 rounded-lg bg-slate-100 p-0.5 text-xs font-semibold text-soft max-xs:text-[11px]">
        {[true, false].map((show) => (
          <button
            type="button"
            class="rounded-md px-3 py-2 hover:text-primary aria-pressed:bg-white aria-pressed:text-primary aria-pressed:shadow-xs max-xs:px-1.5"
            aria-pressed={!!region() === show ? "true" : "false"}
            onClick={() => {
              if (show !== !!region()) pick(show ? previous : "all")
            }}
          >
            {show ? "分区" : "全部层"}
          </button>
        ))}
      </div>
    ) : undefined
  function hold() {
    clearTimeout(dismiss)
  }
  function clear() {
    hold()
    setTip(undefined)
  }
  function clearAll() {
    clear()
    setPinned(undefined)
  }
  function pin(t: Preview) {
    clear()
    setPinned({ ...t, pinned: true })
  }
  function leave() {
    hold()
    dismiss = setTimeout(clear, 220)
  }
  function preview(l: Layer, node: SVGGElement | null) {
    if (!node) return leave()
    if (pinned()?.l === l) return clear()
    hold()
    if (tip()?.node !== node) setTip({ l, node, pinned: false })
  }
  function activate(l: Layer, node: SVGGElement) {
    if (touch) {
      pin({ l, node, pinned: true })
      touch = false
    } else p.c.jump(l)
  }
  function escape(e: KeyboardEvent) {
    if (e.defaultPrevented || document.querySelector("dialog[open]")) return
    const live = tip()
    if (e.key === "Escape") {
      if (!live) pinned()?.node.focus({ preventScroll: true })
      if (live) clear()
      else clearAll()
    }
    if (e.key.toLowerCase() === "p" && !e.ctrlKey && !e.metaKey && live && e.target === live.node) {
      e.preventDefault()
      pin(live)
    }
  }
  createEffect(
    () => p.overview,
    () => {
      window.addEventListener("keydown", escape)
      return () => {
        hold()
        window.removeEventListener("keydown", escape)
      }
    },
  )
  createEffect(width, clearAll)
  // Remount the SVG only when the tile grid changes. A new selection in the
  // same grid must keep the original pointer target for a native double-click.
  const regionKey = () => {
    const g = region()
    return g ? `${g.width}/${g.active?.start ?? "closed"}` : undefined
  }
  const height = () =>
    region() ? regionHeight() : (map()?.height ?? (small() ? narrowHeight(m) : layerHeight(m)))
  const tall = () => {
    const r = region()
    if (r) return Math.ceil(regionHeight() * Math.min(0.94, width() / r.width)) + 12
    const g = map()
    return g ? Math.ceil(g.height * Math.min(g.compact ? 0.97 : 0.87, width() / g.width)) + 12 : 0
  }
  return (
    <div
      ref={board}
      onWheel={(e) => {
        if (!(e.target as Element).closest("[data-preview]")) clear()
      }}
      onPointerDown={(e) => {
        touch = e.pointerType === "touch"
        if (!(e.target as Element).closest(".target,[data-preview]")) clear()
      }}
      class="board relative flex h-[max(530px,100dvh-135px)] flex-col overflow-hidden rounded-xl border border-line bg-white shadow-xs max-sm:h-[max(495px,100dvh-125px)]"
    >
      <div class="relative flex min-h-0 min-w-0 flex-1 flex-col">
        <DiagramCanvas
          grid={!p.overview}
          toolbar={toolbar()}
          maxFit={region() ? 1.14 : undefined}
          onViewport={measure}
          width={region()?.width ?? map()?.width ?? (small() ? 412 : 1100)}
          height={height()}
          label={p.overview ? "模型架构图" : "层结构图"}
          contentHeight={p.overview ? tall() : undefined}
          minContentHeight={p.overview && width() >= 880 ? Math.ceil(height() * 0.8) + 12 : undefined}
          viewKey={p.overview ? (region() ? "regions" : "all") : small() ? "narrow" : "wide"}
        >
          {p.overview ? (
            <>
              <Show when={regionKey()} keyed>
                {(_key) => <RegionFigure {...p} g={region()!} pick={pick} />}
              </Show>
              <Show when={map()} keyed>
                {(layout) => (
                  <ModelFigure
                    {...p}
                    layout={layout}
                    preview={preview}
                    activate={activate}
                    current={tip()?.l ?? pinned()?.l}
                    pinned={pinned()?.l}
                  />
                )}
              </Show>
            </>
          ) : small() ? (
            <Show keyed when={p.ctx}>
              {(ctx) => <NarrowLayer c={p.c} ctx={ctx} />}
            </Show>
          ) : (
            <Show keyed when={p.ctx}>
              {(ctx) => <LayerFigure c={p.c} ctx={ctx} />}
            </Show>
          )}
        </DiagramCanvas>
      </div>
      {!p.overview && m.loop && (
        <button
          style={{ visibility: inLoop(m, p.ctx.l) ? "visible" : "hidden" }}
          class="flex shrink-0 flex-wrap items-center justify-center gap-x-3 gap-y-1 border-t border-line bg-white px-2 py-2.5 text-xs text-soft hover:bg-blue-50"
          onClick={() => p.c.overview()}
          title="返回分区查看循环与门控公式"
        >
          <span class="font-semibold text-primary">Damp Gate</span>
          <span>
            每轮在 L{m.loop.start} 前计算门值，L{m.loop.start + m.loop.length - 1} 后混合输入与输出
          </span>
          <span class="text-primary">查看循环</span>
        </button>
      )}
      {p.overview && (
        <>
          <Legend {...p} />
          <Show when={pinned()} keyed>
            {(t) => <LayerPreview m={m} tip={t} close={clearAll} enter={() => p.c.jump(t.l)} />}
          </Show>
          <Show when={tip()} keyed>
            {(t) => (
              <LayerPreview
                m={m}
                tip={t}
                hold={hold}
                leave={leave}
                pin={() => pin(t)}
                comparing={!!pinned()}
              />
            )}
          </Show>
        </>
      )}
    </div>
  )
}
