import { Icon } from "../visuals"
import {
  canvasFrame,
  cn,
  dialogHeader,
  dialogStyle,
  iconButton,
  button,
  segmented,
  segmentedItem,
} from "./styles"
import { RegionFigure } from "./RegionFigure"
import { inLoop, label, nameOf } from "../domain/model"
import { regionLayout, regions, type Focus } from "../domain/regions"
import { LayerPreview, type Preview } from "./BackbonePreview"
import { createEffect, createMemo, createSignal, lazy, Show, untrack } from "solid-js"
const Formula = lazy(() => import("./Formula"), { export: "Formula" })
import { DiagramCanvas } from "./DiagramCanvas"
import { LayerFigure, layerAnchorY, layerHeight, NarrowLayer, narrowHeight } from "./LayerFigure"
import { ModelFigure } from "./Overview"
import { Legend } from "./Legend"
import { overviewLayout } from "../domain/panorama"
import type { Layer } from "../domain/model"
import type { View } from "../controller"

export function Architecture(p: View & { overview: boolean }) {
  // The parent keys the entire view by model. Layer selection stays reactive below.
  const m = untrack(p.c.model)
  const [measured, measure] = createSignal<number>()
  const width = () => measured() ?? 1100
  const [fullscreen, setFullscreen] = createSignal(false)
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
  let gate!: HTMLDialogElement
  let board!: HTMLDivElement
  const selections = new Map<number, number>()
  let previous: Focus = null
  createEffect(
    () => p.c.route.focus,
    (f) => {
      if (f !== "all") previous = f
    },
  )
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
  const toolbar = () => {
    const contextBadge =
      p.overview && fullscreen() ? (
        <span class="truncate text-ui font-semibold text-ink max-sm:text-caption">
          {nameOf(m)} · 模型全景
        </span>
      ) : undefined
    if (!grouped) return contextBadge
    return (
      <div class="flex min-w-0 items-center gap-2.5">
        <div class={segmented}>
          {[true, false].map((show) => (
            <button
              type="button"
              class={cn(segmentedItem, "px-3 py-1.5 max-xs:px-2")}
              aria-pressed={!!region() === show ? "true" : "false"}
              onClick={() => {
                if (show !== !!region()) pick(show ? previous : "all")
              }}
            >
              {show ? "分区" : "全部层"}
            </button>
          ))}
        </div>
        {contextBadge}
      </div>
    )
  }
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
      if (live) {
        e.preventDefault()
        clear()
        return
      }
      if (pinned()) {
        e.preventDefault()
        pinned()?.node.focus({ preventScroll: true })
        clearAll()
        return
      }
      if (fullscreen()) {
        e.preventDefault()
        setFullscreen(false)
        return
      }
    }
    if (
      e.key.toLowerCase() === "f" &&
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      !e.isComposing &&
      !document.querySelector(".modelPopup,.choicePopup") &&
      !(
        e.target instanceof Element &&
        e.target.closest('input,textarea,select,[contenteditable],[role="combobox"]')
      )
    ) {
      e.preventDefault()
      setFullscreen((v) => !v)
      return
    }
    if (e.key.toLowerCase() === "p" && !e.ctrlKey && !e.metaKey && live && e.target === live.node) {
      e.preventDefault()
      pin(live)
    }
  }
  let previousStepKey: string | undefined
  createEffect(
    () => (p.overview ? "" : `${p.c.route.view}:${p.c.route.step}`),
    (key) => {
      if (previousStepKey && previousStepKey !== key && key.startsWith("module:")) setFullscreen(false)
      previousStepKey = key
    },
  )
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
    // Only expose focusable targets once the first container measurement is available.
    if (!measured()) return
    const g = region()
    return g ? `${g.width}/${g.active?.start ?? "closed"}` : undefined
  }
  const viewKey = () => {
    if (p.overview) return region() ? "regions" : "all"
    // A close-up of Decode's output may have no counterpart in the cache-only view.
    const layout = small() ? "narrow" : "wide"
    return layout + "/" + (p.ctx.phase === "prefill" ? "prefill-" + p.ctx.l.index : "decode")
  }
  const height = () =>
    region() ? regionHeight() : (map()?.height ?? (small() ? narrowHeight(m) : layerHeight(m)))
  const tall = () => {
    const r = region()
    if (r) return Math.ceil(regionHeight() * Math.min(0.94, width() / r.width)) + 12
    const g = map()
    return g ? Math.ceil(g.height * Math.min(g.compact ? 0.97 : 0.87, width() / g.width)) + 24 : 0
  }
  return (
    <div
      ref={board}
      data-fullscreen={fullscreen() ? "true" : undefined}
      onWheel={(e) => {
        if (!(e.target as Element).closest("[data-preview]")) clear()
      }}
      onPointerDown={(e) => {
        touch = e.pointerType === "touch"
        if (!(e.target as Element).closest(".target,[data-preview]")) clear()
      }}
      class={cn("board", canvasFrame(fullscreen()))}
    >
      <div class="relative flex min-h-0 min-w-0 flex-1 flex-col">
        {!p.overview && fullscreen() && (
          <div class="pointer-events-none absolute top-2.5 left-3 z-10 rounded-xl border border-line bg-paper/90 px-3 py-1.5 text-ui font-semibold text-ink shadow-sm backdrop-blur-md max-sm:top-1.5 max-sm:left-1.5 max-sm:px-2 max-sm:text-caption">
            {nameOf(m)} · {label(p.ctx.l)}
          </div>
        )}
        <DiagramCanvas
          grid={!p.overview}
          toolbar={toolbar()}
          maxFit={fullscreen() ? 2.4 : !p.overview ? 2.1 : region() ? 1.14 : undefined}
          fullscreen={fullscreen()}
          onFullscreen={() => setFullscreen((v) => !v)}
          onViewport={measure}
          width={region()?.width ?? map()?.width ?? (small() ? 412 : 1100)}
          height={height()}
          fitContent={!p.overview}
          contentKey={p.overview ? undefined : p.ctx}
          anchorY={p.overview ? undefined : layerAnchorY(p.ctx, small())}
          label={p.overview ? "模型架构图" : "层结构图"}
          contentHeight={p.overview ? tall() : undefined}
          minContentHeight={p.overview && width() >= 880 ? Math.ceil(height() * 0.8) + 12 : undefined}
          viewKey={viewKey()}
        >
          {p.overview ? (
            <>
              <Show when={regionKey()} keyed>
                {(_key) => (
                  <RegionFigure {...p} g={region()!} openGate={() => gate.showModal()} pick={pick} />
                )}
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
      {m.loop && (
        <>
          {!p.overview && (
            <div
              style={{ visibility: inLoop(m, p.ctx.l) ? "visible" : "hidden" }}
              class="flex shrink-0 flex-wrap items-center justify-center gap-x-3 gap-y-1 border-t border-line bg-paper px-3 py-2 text-caption"
            >
              <button
                class="font-semibold text-primary hover:underline"
                aria-haspopup="dialog"
                onClick={() => gate.showModal()}
              >
                Damp Gate · 查看公式
              </button>
              <button
                class="text-soft hover:text-primary"
                aria-label="Damp Gate 查看循环"
                onClick={() => p.c.overview()}
              >
                L{m.loop.start} – L{m.loop.start + m.loop.length - 1} · 查看循环 →
              </button>
            </div>
          )}
          <dialog
            ref={gate}
            aria-label="Damp Gate 详情"
            class={cn(dialogStyle, "w-[min(440px,94vw)] overflow-y-auto text-prose")}
            onClick={(e) => {
              if (e.target === e.currentTarget) gate.close()
            }}
          >
            <div class={cn(dialogHeader, "justify-between")}>
              <b>Damp Gate</b>
              <button class={iconButton} aria-label="关闭门控说明" onClick={() => gate.close()}>
                <Icon name="close" />
              </button>
            </div>
            <div class="space-y-3 p-4 leading-6 text-body">
              <p>
                每轮进入 L{m.loop.start} 前，根据归一化的输入 x 计算门控值 β。L
                {m.loop.start + m.loop.length - 1} 输出 z 后，按 β 保留这轮的更新量。
              </p>
              <div class="rounded-lg border border-primary-border bg-primary-soft px-4 py-3 text-center text-primary">
                <Formula tex="x_{k+1} = x_k + \beta_k (z_k - x_k)" display />
              </div>
              <p>
                首轮混合结果返回 L{m.loop.start}，第二轮复用同一组权重。第二轮混合后进入 L
                {m.loop.start + m.loop.length}。
              </p>
              <div class="flex gap-2">
                {[m.loop.start, m.loop.start + m.loop.length - 1].map((index, i) => (
                  <button
                    class={button}
                    onClick={() => {
                      gate.close()
                      p.c.jump(m.layers[index])
                    }}
                  >
                    {i ? "出口" : "入口"} · L{index} →
                  </button>
                ))}
              </div>
            </div>
          </dialog>
        </>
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
