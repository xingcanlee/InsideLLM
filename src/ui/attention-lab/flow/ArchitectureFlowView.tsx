import { For, Show, createEffect, createMemo, createSignal, onCleanup } from "solid-js"
import { pressed, type Phase } from "../../../domain/model"
import { Icon } from "../../../visuals"
import { CanvasFullscreenButton, type CanvasControls } from "../../DiagramCanvas"
import { Formula } from "../../Formula"
import { cn, iconButton, segmented, segmentedItem } from "../../styles"
import type { Dimensions, DimensionMode } from "./dimensions"
import { DrillDiagramView } from "./DrillDiagrams"
import { MainFlowDiagram, flowOriginY } from "./MainFlowDiagram"
import { DRILLS_FOR_ARCH, type ArchSpec, type DrillId, type NodeInspectInfo } from "./spec"

export function ArchitectureFlowView(p: {
  spec: ArchSpec
  dims: Dimensions
  dimensionMode: DimensionMode
  onDimensionModeChange: (mode: DimensionMode) => void
  resetKey: string
  stage: number
  queryNote?: string
  paused: boolean
  onCaptionVisible: (visible: boolean) => void
  phase: Phase
  onPhaseChange: (ph: Phase) => void
  onStageChange: (stage: number) => void
  registerStageSelect: (select: (stage: number) => void) => void
  fullscreen?: boolean
  onFullscreen: () => void
}) {
  const spec = () => p.spec
  const contextLen = createMemo(() => p.dims.n)
  const drills = createMemo(() => (p.spec.hca ? [] : DRILLS_FOR_ARCH[p.spec.arch]))
  const maxStage = createMemo(() => Math.max(0, spec().steps.length - 1))

  const stage = () => p.stage
  const [drill, setDrill] = createSignal<DrillId | null>(null)
  const [hoverInspect, setHoverInspect] = createSignal<NodeInspectInfo | null>(null)
  const [pinnedInspect, setPinnedInspect] = createSignal<NodeInspectInfo | null>(null)
  const [playing, setPlaying] = createSignal(false)
  const [progress, setProgress] = createSignal(0)
  let stepRail!: HTMLDivElement
  let surface!: HTMLDivElement
  let controls: CanvasControls | undefined

  function positionNode(node: SVGGElement, zoom: boolean) {
    const { x, y, width, height } = node.getBBox()
    const move = zoom ? controls?.focusBox : controls?.reveal
    move?.(x, y - flowOriginY, width, height)
  }
  function focusPinned() {
    const id = pinnedInspect()?.id
    if (!id) return
    const node = surface.querySelector<SVGGElement>(`[data-inspect-id="${CSS.escape(id)}"]`)
    if (node) positionNode(node, true)
  }

  const activeInspect = createMemo(() => pinnedInspect() ?? hoverInspect())

  createEffect(
    () => !drill() && !activeInspect(),
    (visible) => {
      p.onCaptionVisible(visible)
    },
  )

  function handleInspect(info: NodeInspectInfo | null, pin?: boolean) {
    if (pin && info) {
      setPlaying(false)
      setHoverInspect(null)
      setPinnedInspect((cur) => (cur?.id === info.id ? null : info))
      return
    }
    setHoverInspect(info)
  }

  createEffect(
    () => p.resetKey,
    () => {
      setPlaying(false)
      setProgress(0)
      setDrill(null)
      setHoverInspect(null)
      setPinnedInspect(null)
    },
  )

  createEffect(
    () => `${p.phase}:${contextLen()}`,
    () => {
      setPlaying(false)
      setHoverInspect(null)
      setPinnedInspect(null)
    },
  )

  // On a phone the full 1220-unit drawing can shrink below 30%. Follow the
  // newest visible group while stepping, then show the completed diagram.
  const [availableWidth, setAvailableWidth] = createSignal(0)
  const compactRail = createMemo(() => availableWidth() < 200 + spec().steps.length * 172)
  const narrow = () => availableWidth() > 0 && availableWidth() < 640
  let following = false
  function focusStep(manual = false) {
    if (!controls) return
    // Wires often span the entire diagram. Frame the actual operations and
    // tensors, skipping trailing annotations such as the low-rank footnote.
    const groups = Array.from(surface.querySelectorAll<SVGGElement>("g[data-flow-focus]"))
    const targets = "[data-flow-operation]"
    const group = groups.findLast((g) => g.querySelector(targets))
    const inverse = group?.getScreenCTM()?.inverse()
    if (!group || !inverse) return
    const boxes = Array.from(group.querySelectorAll(targets), (node) => node.getBoundingClientRect())
    const start = new DOMPoint(
      Math.min(...boxes.map((b) => b.left)),
      Math.min(...boxes.map((b) => b.top)),
    ).matrixTransform(inverse)
    const end = new DOMPoint(
      Math.max(...boxes.map((b) => b.right)),
      Math.max(...boxes.map((b) => b.bottom)),
    ).matrixTransform(inverse)
    if (manual) setPlaying(false)
    if (following) controls.fit()
    const pad = manual ? 0 : 14
    const width = end.x - start.x
    const height = end.y - start.y
    const target = group.querySelector<SVGGElement>("[data-inspect-id]")
    if (manual && width > availableWidth() && target) positionNode(target, true)
    else controls.focusBox(start.x - pad, start.y - flowOriginY - pad, width + pad * 2, height + pad * 2)
    following = true
  }
  function followStep(complete: boolean) {
    if (complete || stage() === 0 || !narrow()) {
      if (following) controls?.fit()
      following = false
      return
    }
    focusStep()
  }

  createEffect(
    () => [stage(), p.resetKey, drill(), stage() === maxStage(), availableWidth(), p.phase] as const,
    ([, , activeDrill, complete]) => {
      if (activeDrill) return
      const frame = requestAnimationFrame(() => {
        const step = stepRail?.querySelector<HTMLElement>('[aria-pressed="true"]')
        if (!step) return
        followStep(complete)
        const active = step.getBoundingClientRect()
        const rail = stepRail.getBoundingClientRect()
        if (active.left < rail.left) stepRail.scrollLeft += active.left - rail.left
        else if (active.right > rail.right) stepRail.scrollLeft += active.right - rail.right
      })
      return () => cancelAnimationFrame(frame)
    },
  )

  const currentStep = createMemo(() => spec().steps[Math.min(stage(), maxStage())] ?? spec().steps[0])

  createEffect(
    () => p.paused,
    (paused) => {
      if (paused) setPlaying(false)
    },
  )

  createEffect(
    () => playing(),
    (isPlaying) => {
      if (!isPlaying) {
        setProgress(0)
        return
      }
      const stepMs = 1700
      let start = performance.now()
      let rafId = 0
      const tick = (now: number) => {
        if (!playing()) return
        const ratio = Math.min(1, (now - start) / stepMs)
        setProgress(ratio)
        if (ratio >= 1) {
          const cur = stage()
          if (cur < maxStage()) {
            start = now
            setProgress(0)
            p.onStageChange(cur + 1)
          } else {
            setPlaying(false)
            setProgress(0)
            return
          }
        }
        rafId = requestAnimationFrame(tick)
      }
      rafId = requestAnimationFrame(tick)
      return () => cancelAnimationFrame(rafId)
    },
  )

  function togglePlay() {
    if (playing()) {
      setPlaying(false)
      return
    }
    setDrill(null)
    setPinnedInspect(null)
    if (stage() >= maxStage()) {
      p.onStageChange(0)
    }
    setPlaying(true)
  }

  function selectStage(next: number) {
    setHoverInspect(null)
    setPlaying(false)
    setDrill(null)
    setPinnedInspect(null)
    p.onStageChange(Math.min(maxStage(), Math.max(0, next)))
  }
  p.registerStageSelect(selectStage)

  function stepBy(delta: -1 | 1) {
    selectStage(stage() + delta)
  }

  function onKey(e: KeyboardEvent) {
    if (
      e.defaultPrevented ||
      e.metaKey ||
      e.ctrlKey ||
      e.altKey ||
      e.shiftKey ||
      e.isComposing ||
      document.querySelector("dialog:modal,.modelPopup,.choicePopup")
    ) {
      return
    }
    if (e.key === "Escape") {
      if (pinnedInspect()) {
        e.preventDefault()
        setHoverInspect(null)
        setPinnedInspect(null)
        return
      }
      if (drill()) {
        e.preventDefault()
        setDrill(null)
      }
      return
    }
    if (
      drill() ||
      (e.target instanceof Element &&
        e.target.closest(
          'input,textarea,select,[contenteditable],[role="slider"],[role="combobox"],[role="tablist"]',
        ))
    ) {
      return
    }
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return
    e.preventDefault()
    const delta = e.key === "ArrowLeft" ? -1 : 1
    const next = stage() + delta
    stepBy(delta)
    if (e.target instanceof Element && stepRail?.contains(e.target)) {
      stepRail.querySelectorAll("button")[next]?.focus({ preventScroll: true })
    }
  }
  document.addEventListener("keydown", onKey)
  onCleanup(() => document.removeEventListener("keydown", onKey))

  const views = () => (
    <>
      <Show when={!drill() && spec().supportsPhase}>
        <div class={segmented} role="group" aria-label="计算阶段">
          <For each={["prefill", "decode"] as const}>
            {(mode) => (
              <button
                type="button"
                class={cn(segmentedItem, "max-sm:px-1.5")}
                aria-pressed={pressed(p.phase === mode)}
                onClick={() => p.onPhaseChange(mode)}
              >
                {mode === "prefill" ? "Prefill" : "Decode"}
              </button>
            )}
          </For>
        </div>
      </Show>
      <Show when={!drill() || drill() === "absorb" || drill() === "compressor" || drill() === "indexer"}>
        <div class={cn(segmented, "max-sm:order-2")} role="group" aria-label="张量维度">
          <For each={["symbol", "value"] as const}>
            {(mode) => (
              <button
                type="button"
                class={cn(segmentedItem, "max-sm:px-1.5")}
                aria-pressed={pressed(p.dimensionMode === mode)}
                onClick={() => p.onDimensionModeChange(mode)}
              >
                {mode === "symbol" ? "符号" : "数值"}
              </button>
            )}
          </For>
        </div>
      </Show>
      <Show when={!drill() && spec().arch === "rope"}>
        <span class="text-caption text-soft">单头 · 每个位置</span>
      </Show>
      <Show when={drill() === "absorb"}>
        <span class="text-caption text-soft">单样本 · 单头</span>
      </Show>
      <Show when={drill() === "compressor" || drill() === "indexer"}>
        <span class="text-caption text-soft">单样本示意</span>
      </Show>
      <Show when={drills().length > 0}>
        <div
          class={cn(segmented, "max-w-full flex-wrap", !drill() && "max-sm:order-last")}
          role="group"
          aria-label="视图切换"
        >
          <button
            type="button"
            class={cn(segmentedItem, "px-3 max-sm:px-1.5")}
            aria-pressed={pressed(!drill())}
            onClick={() => {
              setHoverInspect(null)
              setPinnedInspect(null)
              setDrill(null)
            }}
          >
            架构全景
          </button>
          <For each={drills()}>
            {(item) => (
              <button
                type="button"
                class={cn(segmentedItem, "px-3 max-sm:px-1.5")}
                aria-pressed={pressed(drill() === item.id)}
                onClick={() => {
                  setPlaying(false)
                  setHoverInspect(null)
                  setPinnedInspect(null)
                  setDrill(item.id)
                }}
              >
                {item.label}
              </button>
            )}
          </For>
        </div>
      </Show>
    </>
  )

  return (
    <div class="flex min-h-0 flex-1 flex-col overflow-hidden">
      <Show when={drill()}>
        <div class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-line bg-paper px-3 py-1.5 max-sm:px-1.5">
          {views()}
          <CanvasFullscreenButton fullscreen={p.fullscreen} onFullscreen={p.onFullscreen} />
        </div>
      </Show>

      <div
        ref={surface}
        class="relative flex min-h-0 flex-1 flex-col overflow-hidden"
        onFocusIn={(e) => {
          const node = e.target
          if (!drill() && node instanceof SVGGElement && node.matches('[role="button"]:focus-visible'))
            positionNode(node, false)
        }}
      >
        <Show
          when={drill()}
          fallback={
            <MainFlowDiagram
              toolbar={views()}
              dims={p.dims}
              controls={(value) => (controls = value)}
              onViewport={(width) => setAvailableWidth(width)}
              onFullscreen={p.onFullscreen}
              spec={spec()}
              phase={p.phase}
              stage={stage()}
              fullscreen={p.fullscreen}
              onDrill={(id) => {
                setPlaying(false)
                setHoverInspect(null)
                setPinnedInspect(null)
                setDrill(id)
              }}
              onInspect={handleInspect}
            />
          }
        >
          {(activeDrill) => (
            <DrillDiagramView
              drill={activeDrill()}
              dims={p.dims}
              spec={spec()}
              phase={p.phase}
              onPhaseChange={p.onPhaseChange}
              fullscreen={p.fullscreen}
              hideHeader={drills().length > 0}
              onBack={() => setDrill(null)}
            />
          )}
        </Show>
      </div>

      <Show when={!drill()}>
        <div class="relative flex shrink-0 flex-col border-t border-line bg-paper">
          <div
            class="pointer-events-none absolute top-0 right-0 left-0 h-[2px] bg-transparent"
            aria-hidden="true"
          >
            <div
              class="h-full bg-primary"
              style={{
                width: `${(progress() * 100).toFixed(2)}%`,
                opacity: playing() ? 1 : 0,
              }}
            />
          </div>

          <div class="flex min-h-10 flex-wrap items-center justify-between gap-x-4 gap-y-1.5 border-b border-line-subtle bg-surface-subtle/45 px-5 py-2 text-ui leading-snug max-sm:px-3 max-sm:text-caption">
            <Show
              when={activeInspect()}
              fallback={
                <div class="flex min-w-0 flex-1 items-baseline gap-2.5">
                  <span class="shrink-0 font-mono text-caption font-semibold text-primary tabular-nums">
                    {stage() + 1} / {spec().steps.length}
                  </span>
                  <p class="min-w-0 text-pretty text-body">
                    {currentStep().caption}
                    <Show when={p.queryNote}>
                      {(note) => (
                        <span
                          data-query-note
                          class="ml-2 inline-block max-w-full text-caption text-primary tabular-nums max-sm:ml-0"
                        >
                          {note()}
                        </span>
                      )}
                    </Show>
                  </p>
                  <Show when={narrow()}>
                    <button
                      type="button"
                      aria-label="聚焦当前步骤"
                      class="min-h-7 shrink-0 text-caption font-medium text-primary hover:underline"
                      onClick={() => focusStep(true)}
                    >
                      聚焦
                    </button>
                  </Show>
                </div>
              }
            >
              {(info) => (
                <div class="flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-1">
                  <span class="shrink-0 text-caption font-semibold text-primary">{info().title}</span>
                  <Show
                    when={info().shapeTex}
                    fallback={
                      <span class="shrink-0 font-mono text-caption font-semibold text-ink">
                        {info().shape}
                      </span>
                    }
                  >
                    {(tex) => (
                      <span class="scroll-surface max-w-full overflow-x-auto py-0.5 text-caption font-medium text-ink">
                        <Formula tex={tex()} />
                      </span>
                    )}
                  </Show>
                  <span class="min-w-0 flex-1 text-pretty text-body max-sm:order-last max-sm:basis-full">
                    {info().detail}
                  </span>
                  <Show when={pinnedInspect()?.id === info().id}>
                    <div class="ml-auto inline-flex shrink-0 items-center gap-3 text-caption font-medium text-primary">
                      <button
                        type="button"
                        class="min-h-7 hover:underline"
                        aria-label="聚焦选中节点"
                        onClick={focusPinned}
                      >
                        聚焦
                      </button>
                      <button
                        type="button"
                        class="min-h-7 hover:underline"
                        onClick={() => setPinnedInspect(null)}
                      >
                        取消固定
                      </button>
                    </div>
                  </Show>
                </div>
              )}
            </Show>
          </div>

          {/* Row 2: Scrollable step selector + playback transport */}
          <div class="flex min-h-10 items-center justify-between gap-2 px-5 py-1.5 max-sm:px-2">
            <div
              ref={stepRail}
              class="scroll-surface flex min-w-0 flex-1 flex-nowrap items-center gap-1 overflow-x-auto max-[380px]:gap-0.5"
              role="group"
              aria-label="分步演示"
            >
              <For each={spec().steps}>
                {(st, idx) => {
                  const active = () => idx() === stage()
                  const built = () => idx() < stage()
                  const numbered = () => compactRail() && (!active() || availableWidth() < 600)
                  return (
                    <button
                      type="button"
                      aria-pressed={pressed(active())}
                      class={cn(
                        "inline-flex h-7 shrink-0 items-center gap-1 rounded-md px-2.5 text-caption whitespace-nowrap transition-colors",
                        numbered() && "w-8 justify-center px-0 max-sm:w-7",
                        active()
                          ? "bg-primary-soft font-semibold text-primary"
                          : built()
                            ? "text-body hover:bg-surface-hover hover:text-ink"
                            : "text-faint hover:bg-surface-hover hover:text-body",
                      )}
                      title={numbered() ? st.label : undefined}
                      onClick={() => selectStage(idx())}
                    >
                      <span class={numbered() ? "sr-only" : undefined}>{st.label}</span>
                      <Show when={numbered()}>
                        <span aria-hidden="true">{idx() + 1}</span>
                      </Show>
                    </button>
                  )
                }}
              </For>
            </div>

            <div class="flex h-7 shrink-0 items-center gap-0.5 rounded-lg border border-line bg-surface-subtle/60 px-0.5">
              <button
                type="button"
                class={cn(iconButton, "size-6 rounded-md text-body hover:bg-paper hover:text-ink")}
                aria-label="上一步"
                disabled={stage() <= 0}
                onClick={() => stepBy(-1)}
              >
                <Icon name="back" />
              </button>
              <button
                type="button"
                aria-pressed={pressed(playing())}
                class={cn(
                  "inline-flex h-6 items-center gap-1 rounded-md px-2 text-caption font-medium whitespace-nowrap transition-colors",
                  playing()
                    ? "bg-primary text-primary-fg hover:bg-primary-hover"
                    : "text-primary hover:bg-primary-soft",
                )}
                aria-label={playing() ? "暂停自动播放" : "自动分步播放"}
                onClick={togglePlay}
              >
                <Icon name={playing() ? "pause" : "play"} />
                <span class="max-[380px]:sr-only">
                  {playing() ? "暂停" : stage() >= maxStage() ? "重新播放" : "继续播放"}
                </span>
              </button>
              <button
                type="button"
                class={cn(iconButton, "size-6 rounded-md text-body hover:bg-paper hover:text-ink")}
                aria-label="下一步"
                disabled={stage() >= maxStage()}
                onClick={() => stepBy(1)}
              >
                <Icon name="next" />
              </button>
            </div>
          </div>
        </div>
      </Show>
    </div>
  )
}
