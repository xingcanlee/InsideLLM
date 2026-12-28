import { lazy, For, Show, createEffect, createMemo, createSignal, onCleanup } from "solid-js"
import type { Controller } from "../../controller"
import { SCENE_MAP, buildLesson, defaultLabState, type SceneId } from "../../domain/attention-lab/scenes"
import { queryBounds } from "../../domain/attention-lab/budget"
import { groupQueries } from "../../domain/mechanisms/attention"
import { pressed, type Phase } from "../../domain/model"
import { Icon } from "../../visuals"
import {
  button,
  canvasFrame,
  cn,
  dialogHeader,
  dialogStyle,
  iconButton,
  segmented,
  segmentedItem,
  subtleButton,
  wrap,
} from "../styles"
import { DetailDrawer } from "./DetailDrawer"
import { EvolutionMapDialog } from "./EvolutionMapDialog"
import { flowDimensions, type DimensionMode } from "./flow/dimensions"
import { ArchitectureFlowView } from "./flow/ArchitectureFlowView"
import { SPINE_SCENES, buildArchSpec, isMainSpineScene, spineArchForScene } from "./flow/spec"
import { MemoryPanel } from "./MemoryPanel"
import { ModelBindPopover } from "./ModelBindPopover"

const Experiment = lazy(() => import("./Experiment"), { export: "Experiment" })

const EXTRA_SHORT: Partial<Record<SceneId, string>> = {
  rope: "RoPE",
  swa: "SWA",
  dsa: "DSA",
  blocks: "MSA/QSA",
  delta: "GDN/KDA",
}

export function AttentionLab(p: { c: Controller }) {
  const c = p.c
  const [mapOpen, setMapOpen] = createSignal(false)
  const [drawerOpen, setDrawerOpen] = createSignal(false)
  const [memoryOpen, setMemoryOpen] = createSignal(false)
  const [fullscreen, setFullscreen] = createSignal(false)

  let memoryDialog!: HTMLDialogElement

  const lab = createMemo(() => c.route.lab ?? defaultLabState("dense", c.model(), c.layer(), true))
  const scene = createMemo(() => lab().scene)
  const bound = createMemo(() => !lab().free)
  const model = createMemo(() => c.model())
  const layer = createMemo(() => c.layer())
  const lesson = createMemo(() => buildLesson(model(), layer(), scene()))
  const sceneMeta = createMemo(() => SCENE_MAP[lab().scene])
  const phase = createMemo<Phase>(() => (lab().decode ? "decode" : "prefill"))
  const arch = createMemo(() => spineArchForScene(lab().scene))
  const spec = createMemo(() => buildArchSpec(arch(), model(), layer(), bound(), phase()))
  const activeFlowStage = createMemo(() => {
    const last = spec().steps.length - 1
    return Math.min(lab().stage ?? last, last)
  })
  const bounds = createMemo(() => (bound() ? queryBounds(lesson(), lab().contextLen) : undefined))
  const [dimensionMode, setDimensionMode] = createSignal<DimensionMode>("symbol")
  const dims = createMemo(() =>
    flowDimensions(
      spec(),
      phase(),
      lab().contextLen,
      dimensionMode(),
      spec().steps[activeFlowStage()].id === "loop" ? bounds()?.second : bounds()?.first,
    ),
  )
  const queryNote = createMemo(() => {
    const result = bounds()
    if (!result || result.budget.isRecurrent) return
    const { heads, first, second, budget } = result
    const step = spec().steps[activeFlowStage()].id
    const prefix = `位置 ${budget.contextLen - 1} · `
    if (layer().attention === "GQA" && step === "cache")
      return prefix + `KV 组 ${c.route.group} 对应 ${groupQueries(model(), c.route.group)}`
    if (step === "window" || step === "ring") return prefix + `窗口内 ${budget.windowEntries} 个位置`
    if (layer().ratio && ["indexer", "reindex", "compress", "pool"].includes(step))
      return prefix + `已完成 ${budget.longEntries} 个槽，最多读取 ${first - budget.windowEntries} 个`
    const count = step === "loop" ? second : first
    return prefix + `单次查询打分上限 ${heads} × ${count}`
  })
  const onMainSpine = createMemo(() => isMainSpineScene(lab().scene))
  function setPhase(ph: Phase) {
    c.patchLab({ decode: ph === "decode" })
  }

  function selectScene(next: SceneId) {
    if (next !== scene()) c.unbindLab(next)
  }

  // Sync native <dialog> for KV Memory Panel
  createEffect(
    () => memoryOpen(),
    (open) => {
      if (!memoryDialog) return
      if (open && !memoryDialog.open) memoryDialog.showModal()
      else if (!open && memoryDialog.open) memoryDialog.close()
    },
  )

  function handleKeyDown(e: KeyboardEvent) {
    if (
      e.metaKey ||
      e.ctrlKey ||
      e.altKey ||
      e.shiftKey ||
      e.defaultPrevented ||
      e.isComposing ||
      mapOpen() ||
      drawerOpen() ||
      memoryOpen() ||
      c.route.op ||
      document.querySelector("dialog[open],.modelPopup,.choicePopup")
    ) {
      return
    }
    if (e.key === "Escape" && fullscreen()) {
      e.preventDefault()
      setFullscreen(false)
      return
    }
    if (
      e.target instanceof Element &&
      e.target.closest('input,textarea,select,[contenteditable],[role="slider"],[role="combobox"]')
    ) {
      return
    }
    if (e.key.toLowerCase() === "f") {
      e.preventDefault()
      setFullscreen((v) => !v)
    }
  }

  window.addEventListener("keydown", handleKeyDown)
  onCleanup(() => window.removeEventListener("keydown", handleKeyDown))

  let memBackdrop = false
  function outsideMemory(e: MouseEvent) {
    const rect = memoryDialog.getBoundingClientRect()
    return (
      e.target === memoryDialog &&
      (e.clientX < rect.left || e.clientX >= rect.right || e.clientY < rect.top || e.clientY >= rect.bottom)
    )
  }

  return (
    <main
      data-attention-lab
      data-fullscreen={fullscreen() ? "true" : undefined}
      class={
        fullscreen()
          ? canvasFrame(true)
          : cn(wrap, "flex h-[max(610px,100dvh-77px)] flex-col max-sm:h-[max(600px,100dvh-65px)]")
      }
    >
      <div
        class={cn(
          "flex min-h-[58px] shrink-0 flex-wrap items-center gap-2 py-2 max-sm:gap-1.5",
          fullscreen() && "border-b border-line px-3",
        )}
      >
        <Show when={!fullscreen()}>
          <button type="button" class={cn(subtleButton, "px-1.5 text-primary")} onClick={() => c.leaveLab()}>
            <Icon name="back" />
            返回
          </button>
        </Show>
        <div
          class={cn(segmented, "max-sm:order-3 max-sm:w-full max-sm:flex-wrap max-sm:justify-between")}
          role="group"
          aria-label="Attention 架构演进主线"
        >
          <For each={SPINE_SCENES}>
            {(item) => (
              <button
                type="button"
                class={cn(segmentedItem, "h-6.5 px-2.5 max-sm:px-1.5")}
                aria-pressed={pressed(lab().scene === item.scene)}
                onClick={() => selectScene(item.scene)}
              >
                {item.scene === "compression" && spec().hca ? "HCA" : item.short}
              </button>
            )}
          </For>
          <button
            type="button"
            class={cn(
              segmentedItem,
              "inline-flex h-6.5 items-center gap-1 px-2.5 whitespace-nowrap max-sm:px-1.5",
            )}
            aria-pressed={pressed(!onMainSpine())}
            aria-label="打开注意力演进地图"
            onClick={() => setMapOpen(true)}
          >
            <span>{onMainSpine() ? "更多" : (EXTRA_SHORT[lab().scene] ?? sceneMeta().shortTitle)}</span>
            <Icon name="chevronDown" />
          </button>
        </div>

        <div class="ml-auto flex min-w-0 flex-wrap items-center gap-1.5 max-sm:contents">
          <div class="contents max-sm:ml-auto max-sm:block">
            <ModelBindPopover
              bound={!lab().free}
              model={model()}
              layer={layer()}
              onBind={(m, idx) => c.bindLab(m, idx)}
              onUnbind={() => c.unbindLab(lab().scene)}
            />
          </div>
          <div class="contents max-sm:grid max-sm:w-full max-sm:grid-cols-3 max-sm:gap-1.5">
            <button
              type="button"
              aria-haspopup="dialog"
              class={cn(button, "max-sm:px-1.5")}
              onClick={() => c.patchLab({ experiment: true })}
            >
              数值实验
            </button>
            <button
              type="button"
              aria-haspopup="dialog"
              class={cn(button, "max-sm:px-1.5")}
              onClick={() => setMemoryOpen(true)}
            >
              显存估算
            </button>
            <button
              type="button"
              aria-haspopup="dialog"
              class={cn(button, "max-sm:px-2")}
              onClick={() => setDrawerOpen(true)}
            >
              公式与源码
            </button>
          </div>
        </div>
      </div>

      <section
        class={cn("flex min-h-0 flex-1 flex-col", !fullscreen() && canvasFrame(false))}
        aria-label={bound() ? spec().title : sceneMeta().title}
      >
        <ArchitectureFlowView
          spec={spec()}
          dims={dims()}
          dimensionMode={dimensionMode()}
          onDimensionModeChange={setDimensionMode}
          resetKey={`${arch()}:${model().id}:${layer().index}:${lab().free}`}
          stage={activeFlowStage()}
          queryNote={queryNote()}
          paused={lab().experiment || drawerOpen() || memoryOpen() || mapOpen() || !!c.route.op}
          phase={phase()}
          onPhaseChange={setPhase}
          onStageChange={(stage) => c.patchLab({ stage })}
          fullscreen={fullscreen()}
          onFullscreen={() => setFullscreen((v) => !v)}
        />
      </section>

      {/* Native <dialog> modal for Real-Model KV Memory & Physical Layout */}
      <dialog
        ref={memoryDialog}
        aria-label="真实模型 KV 访存与物理显存组织"
        class={cn(dialogStyle, "max-h-[88dvh] w-[min(920px,95vw)]")}
        onPointerDown={(e) => {
          memBackdrop = e.button === 0 && outsideMemory(e)
        }}
        onClick={(e) => {
          if (memBackdrop && outsideMemory(e)) setMemoryOpen(false)
          memBackdrop = false
        }}
        onCancel={(e) => {
          e.preventDefault()
          setMemoryOpen(false)
        }}
      >
        <div class={dialogHeader}>
          <span class="text-primary">
            <Icon name="layers" />
          </span>
          <b>KV 访存与物理显存组织</b>

          <button
            type="button"
            class={cn(iconButton, "ml-auto")}
            aria-label="关闭访存面板"
            onClick={() => setMemoryOpen(false)}
          >
            <Icon name="close" />
          </button>
        </div>
        <div class="scroll-surface max-h-[calc(88dvh-54px)] overflow-y-auto overscroll-contain">
          <Show when={memoryOpen()}>
            <MemoryPanel
              example={lab().free ? spec() : undefined}
              lesson={lesson()}
              contextLen={lab().contextLen}
              kvGroups={lab().kvGroups}
              onChangeContext={(len) => c.patchLab({ contextLen: len })}
            />
          </Show>
        </div>
      </dialog>

      <EvolutionMapDialog
        open={mapOpen()}
        activeScene={lab().scene}
        boundModel={lab().free ? null : model()}
        onSelectScene={selectScene}
        onBindModel={(m, idx) => c.bindLab(m, idx)}
        onClose={() => setMapOpen(false)}
      />

      <Show when={lab().experiment}>
        <Experiment state={lab()} lesson={lesson()} change={c.patchLab} />
      </Show>
      <Show when={drawerOpen()}>
        <DetailDrawer
          lesson={lesson()}
          contextLen={lab().contextLen}
          group={c.route.group}
          dims={dims()}
          flowSteps={spec().steps}
          activeFlowStage={activeFlowStage()}
          queryNote={queryNote()}
          model={model()}
          layer={layer()}
          bound={!lab().free}
          phase={phase()}
          pending={c.pending()}
          onClose={() => setDrawerOpen(false)}
          onOpenOperators={(opId) => {
            setDrawerOpen(false)
            c.update({ op: opId })
          }}
        />
      </Show>
    </main>
  )
}
