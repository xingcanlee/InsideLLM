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
  let touch = false,
    dismiss: ReturnType<typeof setTimeout>
  const small = () => width() < 590
  const grouped = p.overview && regions(m).length > 0
  const region = createMemo(() => (grouped ? regionLayout(m, width(), p.c.route.focus) : undefined))
  const map = createMemo(() => (p.overview && !region() ? overviewLayout(m, width()) : undefined))
  let board!: HTMLDivElement
  const selections = new Map<number, number>()
  let previous: Focus = null
  function pick(focus: Focus, reopen = false) {
    clear()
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
      <div class="absolute top-2.5 left-3 z-10 flex rounded-lg bg-slate-100 p-0.5 text-xs font-semibold text-soft max-xs:left-1 max-xs:text-[11px]">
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
  function leave() {
    hold()
    if (!tip()?.pinned) dismiss = setTimeout(clear, 250)
  }
  function preview(l: Layer, node: SVGGElement | null) {
    if (tip()?.pinned) return
    if (!node) {
      leave()
      return
    }
    hold()
    setTip({ l, node, pinned: false })
  }
  function activate(l: Layer, node: SVGGElement) {
    if (touch) {
      hold()
      setTip({ l, node, pinned: true })
      touch = false
    } else p.c.jump(l)
  }
  function escape(e: KeyboardEvent) {
    if (e.key === "Escape") {
      if (tip()?.pinned) tip()?.node.focus({ preventScroll: true })
      clear()
    }
    if (
      e.key.toLowerCase() === "p" &&
      !e.ctrlKey &&
      !e.metaKey &&
      e.target === tip()?.node &&
      tip() &&
      !tip()?.pinned
    ) {
      e.preventDefault()
      setTip({ ...tip()!, pinned: true })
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
  createEffect(width, clear)
  const tall = () => {
    const r = region()
    if (r) return Math.ceil(r.height * Math.min(0.94, width() / r.width)) + 12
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
      style={{
        height: region() && !region()?.active ? tall() + (region()?.small ? 160 : 100) + "px" : undefined,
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
          height={region()?.height ?? map()?.height ?? (small() ? narrowHeight(p.ctx) : layerHeight(p.ctx))}
          label={p.overview ? "模型架构图" : "层结构图"}
          contentHeight={p.overview ? tall() : undefined}
          separateBar={grouped || map()?.compact}
          preserveView={!p.overview}
        >
          {p.overview ? (
            <>
              <Show when={region()} keyed>
                {(g) => <RegionFigure {...p} g={g} pick={pick} />}
              </Show>
              <Show when={map()} keyed>
                {(layout) => (
                  <ModelFigure
                    {...p}
                    layout={layout}
                    preview={preview}
                    activate={activate}
                    current={tip()?.l}
                  />
                )}
              </Show>
            </>
          ) : small() ? (
            <NarrowLayer {...p} />
          ) : (
            <LayerFigure {...p} />
          )}
        </DiagramCanvas>
      </div>
      {!p.overview && m.loop && inLoop(m, p.ctx.l) && (
        <button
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
          <Show when={tip()} keyed>
            {(t) => (
              <LayerPreview
                hold={hold}
                leave={leave}
                pin={() => {
                  hold()
                  setTip({ ...t, pinned: true })
                }}
                m={m}
                tip={t}
                close={clear}
                enter={() => p.c.jump(t.l)}
              />
            )}
          </Show>
        </>
      )}
    </div>
  )
}
