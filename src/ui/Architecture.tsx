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
  let board!: HTMLDivElement
  const [width, measure] = createSignal(innerWidth)
  const [tip, setTip] = createSignal<Preview>()
  let touch = false,
    dismiss: ReturnType<typeof setTimeout>
  const small = () => width() < 590
  const map = createMemo(() => (p.overview ? overviewLayout(m, width()) : undefined))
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
      let frame = 0
      const observer = new ResizeObserver(() => {
        cancelAnimationFrame(frame)
        frame = requestAnimationFrame(() => {
          if (board.clientWidth > 12) measure(board.clientWidth - 12)
        })
      })
      observer.observe(board)
      window.addEventListener("keydown", escape)
      return () => {
        cancelAnimationFrame(frame)
        hold()
        observer.disconnect()
        window.removeEventListener("keydown", escape)
      }
    },
  )
  createEffect(width, clear)
  const tall = () => {
    const g = map()
    return g
      ? Math.ceil(g.height * Math.min(g.compact ? 0.97 : 0.87, width() / g.width)) + (g.compact ? 145 : 51)
      : 0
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
      style={{ "min-height": p.overview ? tall() + "px" : undefined }}
      class="board relative flex h-[max(530px,100dvh-135px)] flex-col overflow-hidden rounded-xl border border-line bg-white shadow-xs max-sm:h-[max(495px,100dvh-125px)]"
    >
      <div class="relative flex min-h-0 min-w-0 flex-1 flex-col">
        <DiagramCanvas
          grid={!p.overview}
          width={map()?.width ?? (small() ? 412 : 1100)}
          height={map()?.height ?? (small() ? narrowHeight(p.ctx) : layerHeight(p.ctx))}
          label={p.overview ? "模型架构图" : "层结构图"}
          scrollPage={p.overview && tall() > innerHeight - 135}
          separateBar={map()?.compact}
          preserveView={!p.overview}
        >
          {p.overview ? (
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
          ) : small() ? (
            <NarrowLayer {...p} />
          ) : (
            <LayerFigure {...p} />
          )}
        </DiagramCanvas>
      </div>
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
