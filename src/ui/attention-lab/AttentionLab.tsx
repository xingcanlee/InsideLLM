import { For, Show, createEffect, createMemo, createSignal, onCleanup } from "solid-js"
import type { Controller } from "../../controller"
import { computeBudget, formatBytes } from "../../domain/attention-lab/budget"
import { SCENE_MAP, buildLesson, type LabState, type SceneId } from "../../domain/attention-lab/scenes"
import { pressed, type Phase } from "../../domain/model"
import { Icon } from "../../visuals"
import { cn, dialogHeader, dialogStyle, iconButton, panel, segmented, segmentedItem, wrap } from "../styles"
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
  const budget = createMemo(() => computeBudget(lesson(), lab().contextLen, lab().kvGroups ?? undefined))

  const toolbarKv = createMemo(() => {
    if (lab().free) {
      return {
        label: "示例 KV",
        bytes: estimateSpecKvBytes(spec(), lab().contextLen),
        title: "当前架构示例参数估算（单层 BF16）；绑定真实模型后自动切为实测模型口径",
      }
    }
    return {
      label: "模型 KV",
      bytes: budget().storageBytes,
      title: "点击查看真实模型单层 KV 显存占用与物理分块布局",
    }
  })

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

  const ghostBtn =
    "inline-flex h-7 shrink-0 items-center gap-1.5 rounded-lg px-2 text-caption font-medium text-body transition-colors hover:bg-surface-hover hover:text-ink focus-visible:outline-2 focus-visible:outline-primary"

  return (
    <main
      data-attention-lab
      data-fullscreen={fullscreen() ? "true" : undefined}
      class={cn(
        fullscreen()
          ? "fixed inset-0 z-40 flex h-dvh w-dvw flex-col overflow-hidden bg-canvas px-4 py-2.5 max-sm:px-2"
          : cn(wrap, "flex h-[calc(100dvh-54px)] flex-col overflow-hidden pt-2 pb-3"),
      )}
    >
      {/* Sleek Unified Control Bar — zero chunky multi-box clutter */}
      <div class="mb-2 flex min-h-10 shrink-0 flex-wrap items-center gap-2 rounded-xl border border-line bg-paper px-2 py-1 shadow-[0_1px_2px_rgb(15_23_42/0.025)] lg:flex-nowrap">
        <button
          type="button"
          class={ghostBtn}
          onClick={() => {
            if (fullscreen()) setFullscreen(false)
            else c.leaveLab()
          }}
        >
          <Icon name="back" />
          <span>{fullscreen() ? "退出全屏" : "返回"}</span>
        </button>

        <span class="h-4 w-px shrink-0 bg-line" aria-hidden="true" />

        {/* Unified Mechanism Switcher: 5-Stage Spine + Seamless More Mechanisms Trigger */}
        <div class={cn(segmented, "shrink-0")} role="group" aria-label="Attention 架构演进主线">
          <For each={SPINE_SCENES}>
            {(item) => (
              <button
                type="button"
                class={cn(segmentedItem, "h-6.5 px-2.5")}
                aria-pressed={pressed(lab().scene === item.scene)}
                onClick={() => selectScene(item.scene)}
              >
                {item.short}
              </button>
            )}
          </For>
          <button
            type="button"
            class={cn(segmentedItem, "inline-flex h-6.5 items-center gap-1 px-2.5 whitespace-nowrap")}
            aria-pressed={pressed(!onMainSpine())}
            aria-label="打开注意力演进地图"
            onClick={() => setMapOpen(true)}
          >
            <span>{onMainSpine() ? "更多" : (EXTRA_SHORT[lab().scene] ?? sceneMeta().shortTitle)}</span>
            <Icon name="chevronDown" />
          </button>
        </div>

        <Show when={spec().supportsPhase}>
          <div class={segmented} title="切换 Prefill 并行与 Decode 单步生成视图">
            {(["prefill", "decode"] as const).map((mode) => (
              <button
                type="button"
                class={cn(segmentedItem, "h-6.5 px-2.5")}
                aria-pressed={pressed(phase() === mode)}
                onClick={() => setPhase(mode)}
              >
                {mode === "prefill" ? "Prefill" : "Decode"}
              </button>
            ))}
          </div>
        </Show>

        {/* Right Minimal Ghost Utility Strip */}
        <div class="ml-auto flex flex-wrap items-center gap-1 lg:flex-nowrap">
          <ModelBindPopover
            bound={!lab().free}
            model={model()}
            layer={layer()}
            onBind={(m, idx) => c.bindLab(m, idx)}
            onUnbind={() => c.unbindLab(lab().scene)}
          />

          <span class="h-3.5 w-px shrink-0 bg-line max-sm:hidden" aria-hidden="true" />

          <button
            type="button"
            aria-expanded={memoryOpen() ? "true" : "false"}
            title={toolbarKv().title}
            class={cn(ghostBtn, memoryOpen() && "bg-primary-soft text-primary")}
            onClick={() => setMemoryOpen(true)}
          >
            <span class="font-mono">
              {toolbarKv().label} · {formatBytes(toolbarKv().bytes)}
            </span>
          </button>

          <button type="button" class={ghostBtn} onClick={() => setDrawerOpen(true)}>
            <Icon name="formula" />
            <span class="max-md:hidden">公式与源码</span>
          </button>

          <button
            type="button"
            class={cn(
              iconButton,
              "size-7 rounded-lg text-body hover:bg-surface-hover hover:text-ink aria-pressed:bg-primary-soft aria-pressed:text-primary",
            )}
            aria-label={fullscreen() ? "退出全屏" : "全屏查看"}
            aria-pressed={pressed(fullscreen())}
            title={fullscreen() ? "退出全屏 (Esc / F)" : "全屏查看 (F)"}
            onClick={() => setFullscreen((v) => !v)}
          >
            <Icon name={fullscreen() ? "collapse" : "expand"} />
          </button>
        </div>
      </div>

      {/* Unified Full-Canvas SVG Architecture Flow Stage (All 10 Mechanisms) */}
      <section
        class={cn(panel, "flex min-h-0 flex-1 flex-col overflow-hidden")}
        aria-label={sceneMeta().title}
      >
        <ArchitectureFlowView
          arch={arch()}
          model={model()}
          layer={layer()}
          bound={!lab().free}
          phase={phase()}
          onPhaseChange={setPhase}
          fullscreen={fullscreen()}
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
          <span class="hidden text-caption text-soft sm:inline">单层真实模型估算与 Cache 布局</span>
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
        step={lesson().steps[0]}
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
