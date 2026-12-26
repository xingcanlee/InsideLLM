import { For, Show, createEffect, createMemo, createSignal, onCleanup } from "solid-js"
import type { Controller } from "../../controller"
import { formatBytes } from "../../domain/attention-lab/budget"
import { SCENE_MAP, buildLesson, type LabState, type SceneId } from "../../domain/attention-lab/scenes"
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
import { ArchitectureFlowView } from "./flow/ArchitectureFlowView"
import {
  SPINE_SCENES,
  buildArchSpec,
  estimateSpecKvBytes,
  isMainSpineScene,
  spineArchForScene,
} from "./flow/spec"
import { MemoryPanel } from "./MemoryPanel"
import { ModelBindPopover } from "./ModelBindPopover"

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
  const [activeFlowStage, setActiveFlowStage] = createSignal(0)

  let memoryDialog!: HTMLDialogElement

  const lab = createMemo<LabState>(() => {
    return (
      c.route.lab ?? {
        scene: "dense",
        stage: 0,
        free: true,
        query: 5,
        head: 0,
        decode: false,
        scaled: true,
        rope: true,
        absorb: true,
        coupledRope: false,
        channelDecay: false,
        meanPool: false,
        sinkBias: 0.5,
        contextLen: 8192,
        freqIdx: 0,
        keyPos: 1,
        kvGroups: null,
      }
    )
  })

  const model = createMemo(() => c.model())
  const layer = createMemo(() => c.layer())
  const lesson = createMemo(() => buildLesson(model(), layer(), lab().scene))
  const sceneMeta = createMemo(() => SCENE_MAP[lab().scene])
  const phase = createMemo<Phase>(() => (lab().decode ? "decode" : "prefill"))
  const arch = createMemo(() => spineArchForScene(lab().scene))
  const spec = createMemo(() => buildArchSpec(arch(), model(), layer(), !lab().free, phase()))
  const onMainSpine = createMemo(() => isMainSpineScene(lab().scene))
  function setPhase(ph: Phase) {
    c.patchLab({ decode: ph === "decode" })
  }

  function selectScene(scene: SceneId) {
    if (lab().free) {
      c.unbindLab(scene)
    } else {
      c.patchLab({ scene, stage: 0 })
    }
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
                {item.short}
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

        <div class="ml-auto flex min-w-0 flex-wrap items-center gap-1.5">
          <ModelBindPopover
            bound={!lab().free}
            model={model()}
            layer={layer()}
            onBind={(m, idx) => c.bindLab(m, idx)}
            onUnbind={() => c.unbindLab(lab().scene)}
          />

          <button
            type="button"
            aria-haspopup="dialog"
            class={cn(button, "max-sm:px-2")}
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

      <section
        class={cn("flex min-h-0 flex-1 flex-col", !fullscreen() && canvasFrame(false))}
        aria-label={sceneMeta().title}
      >
        <ArchitectureFlowView
          arch={arch()}
          model={model()}
          layer={layer()}
          bound={!lab().free}
          phase={phase()}
          onPhaseChange={setPhase}
          onStageChange={setActiveFlowStage}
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
          <Show when={lab().free}>
            <div class="flex flex-wrap items-baseline gap-x-3 px-5 pt-5 text-ui max-sm:px-3.5">
              <b>{spec().title}</b>
              <span class="text-soft">
                示例单层 · BF16 · {lab().contextLen.toLocaleString("en-US")} tokens
              </span>
              <span class="font-mono text-primary">
                {formatBytes(estimateSpecKvBytes(spec(), lab().contextLen))}
              </span>
            </div>
          </Show>
          <MemoryPanel
            lesson={lesson()}
            contextLen={lab().contextLen}
            kvGroups={lab().kvGroups}
            onChangeContext={(len) => c.patchLab({ contextLen: len })}
          />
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

      <DetailDrawer
        open={drawerOpen()}
        lesson={lesson()}
        step={
          lesson().steps[Math.min(activeFlowStage(), Math.max(0, lesson().steps.length - 1))] ??
          lesson().steps[0]
        }
        flowSteps={spec().steps}
        activeFlowStage={activeFlowStage()}
        model={model()}
        layer={layer()}
        bound={!lab().free}
        phase={phase()}
        onClose={() => setDrawerOpen(false)}
        onOpenOperators={(opId) => {
          setDrawerOpen(false)
          c.update({ op: opId })
        }}
      />
    </main>
  )
}
