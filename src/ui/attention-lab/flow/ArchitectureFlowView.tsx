import { For, Show, createEffect, createMemo, createSignal, onCleanup } from "solid-js"
import { pressed, type Layer, type Model, type Phase } from "../../../domain/model"
import { Icon } from "../../../visuals"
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
  fullscreen?: boolean
}) {
  const spec = createMemo(() => buildArchSpec(p.arch, p.model, p.layer, p.bound, p.phase))
  const drills = createMemo(() => DRILLS_FOR_ARCH[p.arch])
  const maxStage = createMemo(() => Math.max(0, spec().steps.length - 1))

  const [stage, setStage] = createSignal(maxStage())
  const [drill, setDrill] = createSignal<DrillId | null>(null)
  const [inspect, setInspect] = createSignal<NodeInspectInfo | null>(null)
  const [playing, setPlaying] = createSignal(false)
  const [progress, setProgress] = createSignal(0)
  let stepRail!: HTMLDivElement

  const resetKey = createMemo(() => `${p.arch}:${p.model.id}:${p.layer.index}:${p.bound ? 1 : 0}`)
  let lastResetKey = resetKey()
  createEffect(resetKey, (key) => {
    if (key === lastResetKey) return
    lastResetKey = key
    setPlaying(false)
    setProgress(0)
    setDrill(null)
    setInspect(null)
    setStage(maxStage())
  })

  // Keep active step pill visible inside horizontal scrollable step bar during playback & narrow viewports
  createEffect(
    () => [stage(), p.arch, drill()] as const,
    () => {
      if (drill()) return
      requestAnimationFrame(() => {
        stepRail
          ?.querySelector<HTMLElement>('[aria-pressed="true"]')
          ?.scrollIntoView({ inline: "nearest", block: "nearest" })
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
    if (stage() >= maxStage()) {
      setStage(0)
    }
    setPlaying(true)
  }

  function stepBy(delta: -1 | 1) {
    setPlaying(false)
    setDrill(null)
    setStage((cur) => Math.min(maxStage(), Math.max(0, cur + delta)))
  }

  function onKey(e: KeyboardEvent) {
    if (e.defaultPrevented || document.querySelector("dialog[open],.modelPopup,.choicePopup")) return
    if (e.key === "Escape" && drill()) {
      e.preventDefault()
      setDrill(null)
    }
  }
  window.addEventListener("keydown", onKey)
  onCleanup(() => window.removeEventListener("keydown", onKey))

  return (
    <div class="flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Unified Slim Sub-View Switcher (1-click access to GQA Grouping, MLA Absorption, CSA Compressor/Indexer, CSA2 Cross-Layer) */}
      <Show when={drills().length > 0}>
        <div class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-line-subtle bg-paper px-4 py-1.5 max-sm:px-2.5">
          <div class={segmented} role="group" aria-label="视图切换">
            <button
              type="button"
              class={cn(segmentedItem, "px-3")}
              aria-pressed={pressed(!drill())}
              onClick={() => {
                setInspect(null)
                setDrill(null)
              }}
            >
              架构全景
            </button>
            <For each={drills()}>
              {(item) => (
                <button
                  type="button"
                  class={cn(segmentedItem, "px-3")}
                  aria-pressed={pressed(drill() === item.id)}
                  onClick={() => {
                    setPlaying(false)
                    setInspect(null)
                    setDrill(item.id)
                  }}
                >
                  {item.label}
                </button>
              )}
            </For>
          </div>
          <span class="hidden text-caption text-soft md:inline">
            {drill()
              ? "按 Esc 或切回「架构全景」返回主数据流图"
              : "点击画布内带展开底栏的模块，或直接使用左侧标签切换子图"}
          </span>
        </div>
      </Show>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <Show
          when={drill()}
          fallback={
            <MainFlowDiagram
              spec={spec()}
              phase={p.phase}
              stage={stage()}
              fullscreen={p.fullscreen}
              onDrill={(id) => {
                setPlaying(false)
                setInspect(null)
                setDrill(id)
              }}
              onInspect={setInspect}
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

      {/* Two-row Bottom Bar: Full Non-Truncating Explanation / Hover Spec + Auto-Scrolling Stepper */}
      <Show when={!drill()}>
        <div class="relative flex shrink-0 flex-col border-t border-line-subtle bg-paper">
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

          {/* Row 1: Complete step caption or hovered node specification (zero ellipsis truncation!) */}
          <div class="flex min-h-9 items-center gap-2.5 border-b border-line-subtle/70 bg-surface-subtle/50 px-4 py-1.5 text-ui leading-snug max-sm:px-2.5 max-sm:text-caption">
            <Show
              when={inspect()}
              fallback={
                <>
                  <span class="shrink-0 rounded-md border border-primary-border/70 bg-primary-soft px-1.5 py-0.5 font-mono text-[11px] font-semibold text-primary">
                    {stage() + 1} / {spec().steps.length}
                  </span>
                  <p class="min-w-0 flex-1 text-body">{currentStep().caption}</p>
                </>
              }
            >
              {(info) => (
                <div class="flex min-w-0 flex-1 flex-wrap items-center gap-x-2.5 gap-y-1">
                  <span class="shrink-0 rounded-md border border-primary-border bg-primary-soft px-2 py-0.5 text-caption font-semibold text-primary">
                    {info().title}
                  </span>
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
                  <span class="min-w-0 text-body">{info().detail}</span>
                </div>
              )}
            </Show>
          </div>

          {/* Row 2: Scrollable step selector + playback transport */}
          <div class="flex min-h-10 items-center justify-between gap-2 px-4 py-1.5 max-sm:px-2.5">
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
                        "inline-flex h-7 shrink-0 items-center gap-1 rounded-lg px-2.5 text-caption whitespace-nowrap transition-colors",
                        active()
                          ? "bg-primary-soft font-semibold text-primary"
                          : built()
                            ? "text-body hover:bg-surface-hover hover:text-ink"
                            : "text-faint hover:bg-surface-hover hover:text-body",
                      )}
                      onClick={() => {
                        setPlaying(false)
                        setStage(idx())
                      }}
                    >
                      <span>{st.label}</span>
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
