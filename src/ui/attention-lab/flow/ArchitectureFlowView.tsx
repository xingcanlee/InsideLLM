import { For, Show, createEffect, createMemo, createSignal, onCleanup } from "solid-js"
import { pressed, type Layer, type Model, type Phase } from "../../../domain/model"
import { Icon } from "../../../visuals"
import { CanvasFullscreenButton } from "../../DiagramCanvas"
import { Formula } from "../../Formula"
import { cn, iconButton, segmented, segmentedItem } from "../../styles"
import { DrillDiagramView } from "./DrillDiagrams"
import { MainFlowDiagram } from "./MainFlowDiagram"
import { DRILLS_FOR_ARCH, buildArchSpec, type DrillId, type NodeInspectInfo, type SpineArch } from "./spec"

export function ArchitectureFlowView(p: {
  arch: SpineArch
  model: Model
  layer: Layer
  bound: boolean
  phase: Phase
  onPhaseChange: (ph: Phase) => void
  onStageChange?: (stage: number) => void
  fullscreen?: boolean
  onFullscreen: () => void
}) {
  const spec = createMemo(() => buildArchSpec(p.arch, p.model, p.layer, p.bound, p.phase))
  const drills = createMemo(() => DRILLS_FOR_ARCH[p.arch])
  const maxStage = createMemo(() => Math.max(0, spec().steps.length - 1))

  const [stage, setStage] = createSignal(maxStage())
  const [drill, setDrill] = createSignal<DrillId | null>(null)
  const [hoverInspect, setHoverInspect] = createSignal<NodeInspectInfo | null>(null)
  const [pinnedInspect, setPinnedInspect] = createSignal<NodeInspectInfo | null>(null)
  const [playing, setPlaying] = createSignal(false)
  const [progress, setProgress] = createSignal(0)
  let stepRail!: HTMLDivElement

  const activeInspect = createMemo(() => hoverInspect() ?? pinnedInspect())

  function handleInspect(info: NodeInspectInfo | null, pin?: boolean) {
    if (pin && info) {
      setPinnedInspect((cur) => (cur?.id === info.id ? null : info))
      return
    }
    setHoverInspect(info)
  }

  createEffect(
    () => stage(),
    (s) => {
      p.onStageChange?.(s)
    },
  )

  const resetKey = createMemo(() => `${p.arch}:${p.model.id}:${p.layer.index}:${p.bound ? 1 : 0}`)
  let lastResetKey = resetKey()
  createEffect(resetKey, (key) => {
    if (key === lastResetKey) return
    lastResetKey = key
    setPlaying(false)
    setProgress(0)
    setDrill(null)
    setHoverInspect(null)
    setPinnedInspect(null)
    setStage(maxStage())
  })

  // Keep active step pill visible inside horizontal scrollable step bar during playback & narrow viewports
  createEffect(
    () => [stage(), p.arch, drill()] as const,
    () => {
      if (drill()) return
      requestAnimationFrame(() => {
        const step = stepRail?.querySelector<HTMLElement>('[aria-pressed="true"]')
        if (!step) return
        const active = step.getBoundingClientRect()
        const rail = stepRail.getBoundingClientRect()
        if (active.left < rail.left) stepRail.scrollLeft += active.left - rail.left
        else if (active.right > rail.right) stepRail.scrollLeft += active.right - rail.right
      })
    },
  )

  const currentStep = createMemo(() => spec().steps[Math.min(stage(), maxStage())] ?? spec().steps[0])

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
            setStage(cur + 1)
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
      setStage(0)
    }
    setPlaying(true)
  }

  function stepBy(delta: -1 | 1) {
    setPlaying(false)
    setDrill(null)
    setPinnedInspect(null)
    setStage((cur) => Math.min(maxStage(), Math.max(0, cur + delta)))
  }

  function onKey(e: KeyboardEvent) {
    if (
      e.defaultPrevented ||
      e.metaKey ||
      e.ctrlKey ||
      e.altKey ||
      e.isComposing ||
      document.querySelector("dialog[open],.modelPopup,.choicePopup")
    ) {
      return
    }
    if (e.key === "Escape") {
      if (pinnedInspect()) {
        e.preventDefault()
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
        e.target.closest('input,textarea,select,[contenteditable],[role="slider"],[role="combobox"],button'))
    ) {
      return
    }
    if (e.key === "ArrowLeft") {
      e.preventDefault()
      stepBy(-1)
    } else if (e.key === "ArrowRight") {
      e.preventDefault()
      stepBy(1)
    }
  }
  window.addEventListener("keydown", onKey)
  onCleanup(() => window.removeEventListener("keydown", onKey))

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

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <Show
          when={drill()}
          fallback={
            <MainFlowDiagram
              toolbar={views()}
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
                  <p class="min-w-0 text-pretty text-body">{currentStep().caption}</p>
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
                      <span class="shrink-0 text-caption font-medium text-ink">
                        <Formula tex={tex()} />
                      </span>
                    )}
                  </Show>
                  <span class="min-w-0 flex-1 text-pretty text-body">{info().detail}</span>
                  <Show when={pinnedInspect()?.id === info().id}>
                    <button
                      type="button"
                      class="ml-auto shrink-0 text-caption font-medium text-primary hover:underline"
                      onClick={() => setPinnedInspect(null)}
                    >
                      取消固定
                    </button>
                  </Show>
                </div>
              )}
            </Show>
          </div>

          {/* Row 2: Scrollable step selector + playback transport */}
          <div class="flex min-h-10 items-center justify-between gap-2 px-5 py-1.5 max-sm:px-2">
            <div
              ref={stepRail}
              class="scroll-surface flex min-w-0 flex-1 flex-nowrap items-center gap-1 overflow-x-auto"
              role="group"
              aria-label="逐步搭建步骤"
            >
              <For each={spec().steps}>
                {(st, idx) => {
                  const active = () => idx() === stage()
                  const built = () => idx() < stage()
                  return (
                    <button
                      type="button"
                      aria-pressed={pressed(active())}
                      class={cn(
                        "inline-flex h-7 shrink-0 items-center gap-1 rounded-md px-2.5 text-caption whitespace-nowrap transition-colors max-sm:w-7 max-sm:justify-center max-sm:px-0",
                        active()
                          ? "bg-primary-soft font-semibold text-primary"
                          : built()
                            ? "text-body hover:bg-surface-hover hover:text-ink"
                            : "text-faint hover:bg-surface-hover hover:text-body",
                      )}
                      onClick={() => {
                        setPlaying(false)
                        setPinnedInspect(null)
                        setStage(idx())
                      }}
                    >
                      <span class="max-sm:sr-only">{st.label}</span>
                      <span class="sm:hidden" aria-hidden="true">
                        {idx() + 1}
                      </span>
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
                aria-label={playing() ? "暂停逐步搭建" : "逐步搭建演示"}
                onClick={togglePlay}
              >
                <Icon name={playing() ? "pause" : "play"} />
                <span>{playing() ? "暂停" : stage() >= maxStage() ? "从头推演" : "继续推演"}</span>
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
