import { cn, iconButton } from "./styles"
import { createEffect, createSignal, untrack } from "solid-js"
import type { JSX } from "@solidjs/web"
import { select } from "d3-selection"
import { zoom, zoomIdentity, zoomTransform, type D3ZoomEvent } from "d3-zoom"
import { Icon } from "../visuals"
import { ArrowTip } from "./Glyphs"

export function CanvasFullscreenButton(p: { fullscreen?: boolean; onFullscreen: () => void }) {
  return (
    <button
      type="button"
      class={cn(
        iconButton,
        "fullscreenToggle ml-0.5 rounded-l-none border-l border-line pl-1.5 aria-pressed:bg-primary-soft aria-pressed:text-primary",
      )}
      aria-label={p.fullscreen ? "退出全屏" : "全屏查看"}
      aria-pressed={p.fullscreen ? "true" : "false"}
      title={p.fullscreen ? "退出全屏 (Esc)" : "全屏查看 (F)"}
      onClick={p.onFullscreen}
    >
      <Icon name={p.fullscreen ? "collapse" : "expand"} />
    </button>
  )
}

export type CanvasControls = {
  fit: () => void
  reveal: (x: number, y: number, width: number, height: number) => void
  focusBox: (x: number, y: number, width: number, height: number) => void
}
export function DiagramCanvas(p: {
  width: number
  height: number
  originY?: number
  // Measure visible SVG content on a layout change. Manual layer views follow their anchor.
  fitContent?: boolean
  contentKey?: object
  anchorY?: number
  label: string
  children: JSX.Element
  grid?: boolean
  viewKey?: string
  toolbar?: JSX.Element
  docked?: boolean
  minContentHeight?: number
  contentHeight?: number
  padding?: number
  maxFit?: number
  fullscreen?: boolean
  onFullscreen?: () => void
  onViewport?: (availableWidth: number) => void
  onInitialFit?: (width: number) => void
  controls?: (c: CanvasControls) => void
}) {
  const [scale, setScale] = createSignal(1)
  const min = 0.08,
    max = 5
  let surface!: SVGSVGElement, drawing!: SVGGElement, viewport!: HTMLDivElement
  const [scrollable, setScrollable] = createSignal(false)
  const zoomHint = () =>
    scrollable() ? "滚轮滚动，按住 Ctrl 或 Command 滚轮缩放" : "拖动平移，滚轮或双指缩放"
  const [fitScale, setFitScale] = createSignal(1)
  const behavior = zoom<SVGSVGElement, unknown>()
    .scaleExtent([min, max])
    .clickDistance(5)
    .filter((e) => {
      if (e.type === "wheel" && viewport.scrollHeight > viewport.clientHeight + 1 && !e.ctrlKey && !e.metaKey)
        return false
      return (!e.ctrlKey || e.type === "wheel") && !e.button
    })
    .on("zoom", (e: D3ZoomEvent<SVGSVGElement, unknown>) => {
      drawing.setAttribute("transform", e.transform.toString())
      setScale(e.transform.k)
    })
  // Each layout has its own coordinates. Reuse a camera only while those bounds match.
  type Frame = { cx: number; cy: number; w: number; h: number; anchorY?: number }
  const views = new Map<string, Frame & { zoom: number; scale: number; x: number; y: number }>()
  let last: (Frame & { x: number; y: number; k: number; key?: string }) | undefined
  const padSize = () => p.padding ?? (p.contentHeight === undefined && !p.controls ? 16 : 6)
  function fit(keep = false) {
    const { clientWidth: x, clientHeight: y } = surface,
      pad = padSize()
    if (x <= 2 * pad || y <= 2 * pad) return
    // Keep the previous frame inside the viewport while the rows reflow.
    surface.setAttribute("viewBox", "0 0 " + x + " " + y)
    const box = p.fitContent ? drawing.getBBox() : undefined
    const bounds = box?.width && box.height ? box : undefined
    const width = bounds?.width ?? p.width
    const height = bounds?.height ?? p.height
    const k = Math.min((x - 2 * pad) / width, (y - 2 * pad) / height, p.maxFit ?? 1.55)
    const prev = last
    const centerX = bounds ? bounds.x + bounds.width / 2 : p.width / 2
    const centerY = bounds ? bounds.y + bounds.height / 2 : p.height / 2
    last = {
      x,
      y,
      k,
      w: p.width,
      h: p.height,
      cx: centerX,
      cy: centerY,
      key: p.viewKey,
      anchorY: p.anchorY,
    }
    setFitScale(k)
    const halfWidth = width / 2 + (x * 0.36) / k
    const halfHeight = height / 2 + (y * 0.36) / k
    behavior.translateExtent([
      [centerX - halfWidth, centerY - halfHeight],
      [centerX + halfWidth, centerY + halfHeight],
    ])
    if (prev?.key) {
      const t = zoomTransform(surface)
      const [cx, cy] = t.invert([prev.x / 2, prev.y / 2])
      // Only a manual camera follows the same stage across layers. Fit stays centered.
      const moved =
        Math.abs(t.k - prev.k) > 1e-6 || Math.abs(cx - prev.cx) > 0.5 || Math.abs(cy - prev.cy) > 0.5
      if (!moved) views.delete(prev.key)
      else
        views.set(prev.key, {
          cx,
          cy,
          zoom: t.k / prev.k,
          scale: t.k,
          x: prev.x,
          y: prev.y,
          w: prev.w,
          h: prev.h,
          anchorY: prev.anchorY,
        })
    }
    const view = keep && p.viewKey && views.get(p.viewKey)
    if (view && view.w === p.width && view.h === p.height) {
      const { cx } = view
      const cy =
        view.cy + (view.anchorY !== undefined && p.anchorY !== undefined ? p.anchorY - view.anchorY : 0)
      const sameViewport = view.x === x && view.y === y
      const z = sameViewport ? view.scale : Math.min(max, Math.max(min, k * view.zoom))
      select(surface).call(
        behavior.transform,
        zoomIdentity.translate(x / 2 - z * cx, y / 2 - z * cy).scale(z),
      )
      return
    }
    select(surface).call(
      behavior.transform,
      zoomIdentity.translate(x / 2 - centerX * k, y / 2 - centerY * k).scale(k),
    )
    if (!prev) p.onInitialFit?.(x)
  }
  function reveal(x: number, y: number, w: number, h: number) {
    const { clientWidth: width, clientHeight: height } = surface
    const t = zoomTransform(surface)
    if (t.applyX(x) >= 8 && t.applyY(y) >= 8 && t.applyX(x + w) <= width - 8 && t.applyY(y + h) <= height - 8)
      return
    select(surface).call(behavior.translateTo, x + w / 2, y + h / 2)
  }
  function focusBox(x: number, y: number, w: number, h: number) {
    const { clientWidth: width, clientHeight: height } = surface
    const k = Math.min((width - 24) / w, (height - 24) / h, Math.max(1.15, zoomTransform(surface).k))
    if (k <= 0) return
    select(surface).call(
      behavior.transform,
      zoomIdentity
        .translate(width / 2, height / 2)
        .scale(k)
        .translate(-x - w / 2, -y - h / 2),
    )
  }
  function adjust(by: number) {
    select(surface).call(behavior.scaleBy, by)
  }
  createEffect(
    () => true,
    () => {
      const node = select(surface)
      node.call(behavior).on("dblclick.zoom", null)
      p.controls?.({ fit, reveal, focusBox })
      function measureViewport() {
        if (!p.onViewport) return
        const available = surface.clientWidth - 2 * padSize()
        if (available > 0) p.onViewport(available)
      }
      // Resolve the initial row layout before the browser paints the fallback width.
      measureViewport()
      let frame = 0
      const observer = new ResizeObserver(() => {
        // A transform does not resize the canvas. Only row layout can change
        // its outer height, so defer that update outside the observer cycle.
        setScrollable(viewport.scrollHeight > viewport.clientHeight + 1)
        fit(true)
        if (!p.onViewport) return
        cancelAnimationFrame(frame)
        frame = requestAnimationFrame(measureViewport)
      })
      observer.observe(surface)
      observer.observe(viewport)
      return () => {
        cancelAnimationFrame(frame)
        observer.disconnect()
        node.on(".zoom", null)
      }
    },
  )
  createEffect(
    () => [p.width, p.height, p.viewKey, p.contentKey, p.anchorY, p.fitContent],
    () => untrack(() => fit(true)),
  )
  let previousFullscreen: boolean | undefined
  createEffect(
    () => p.fullscreen,
    (full) => {
      if (previousFullscreen !== undefined && previousFullscreen !== full) {
        views.clear()
        requestAnimationFrame(() => untrack(() => fit(false)))
      }
      previousFullscreen = full
    },
  )
  return (
    <>
      <div
        class={cn(
          "boardBar z-10 flex shrink-0 items-center",
          p.contentHeight !== undefined || p.docked
            ? cn(
                "gap-2 border-b border-line bg-paper/95 px-3 py-1.5 backdrop-blur-sm max-sm:px-1.5",
                p.docked &&
                  "flex-wrap max-[380px]:gap-1 max-[380px]:[&_.fullscreenToggle]:w-6 max-[380px]:[&_.zoomBar_button]:w-6 max-[380px]:[&_.zoomBar_span]:w-9",
              )
            : cn(
                "rounded-xl border border-line bg-paper/90 p-0.5 shadow-sm backdrop-blur-md",
                p.controls
                  ? "mt-2.5 mr-3 self-end"
                  : "absolute top-2.5 right-2.5 max-sm:top-1.5 max-sm:right-1.5",
              ),
        )}
      >
        {p.toolbar}
        {!p.toolbar && scrollable() && (
          <span class="pl-1 text-caption whitespace-nowrap text-soft max-sm:hidden" title={zoomHint()}>
            拖动平移 · Ctrl 缩放
          </span>
        )}
        <div
          class="zoomBar ml-auto flex items-center gap-0.5 max-sm:gap-0"
          role="group"
          aria-label="画布缩放"
          aria-description={zoomHint()}
          title={zoomHint()}
        >
          <button
            class={iconButton}
            disabled={scale() <= min}
            aria-label="缩小画布"
            onClick={() => adjust(0.8)}
          >
            <Icon name="minus" />
          </button>
          <span class="w-11 text-center font-mono text-caption font-medium text-body">
            {Math.round(scale() * 100)}%
          </span>
          <button
            class={iconButton}
            disabled={scale() >= max}
            aria-label="放大画布"
            onClick={() => adjust(1.25)}
          >
            <Icon name="plus" />
          </button>
          <button
            class={cn(iconButton, "ml-1 rounded-l-none border-l border-line pl-1.5")}
            aria-label="适应画布"
            title="适应画布"
            onClick={() => fit()}
          >
            <Icon name="reset" />
          </button>
        </div>
        {p.onFullscreen && <CanvasFullscreenButton fullscreen={p.fullscreen} onFullscreen={p.onFullscreen} />}
      </div>
      <div
        class={cn(
          "canvasViewport flex min-h-0 min-w-0 flex-1 flex-col",
          p.contentHeight !== undefined && "scroll-surface scroll-stable overflow-y-auto overscroll-contain",
        )}
        ref={viewport}
      >
        <svg
          class={cn(
            "paper block min-h-0 w-full flex-1 cursor-grab touch-none select-none active:cursor-grabbing",
            p.grid !== false && "dot-grid",
          )}
          style={{
            "min-height":
              p.contentHeight !== undefined
                ? `min(${p.contentHeight}px, max(100%, ${p.minContentHeight ?? p.contentHeight}px))`
                : undefined,
            "touch-action": scrollable() && scale() <= fitScale() ? "pan-y" : "none",
          }}
          ref={surface}
          aria-label={p.label}
        >
          <ArrowTip />
          {/* Keep text bounds independent of the previous zoom when fitting a new step. */}
          <g ref={drawing} text-rendering={p.fitContent ? "geometricPrecision" : undefined}>
            {p.originY ? <g transform={`translate(0 ${-p.originY})`}>{p.children}</g> : p.children}
          </g>
        </svg>
      </div>
    </>
  )
}
