import { maskedMemoryFormula } from "../domain/mechanisms/formulas"
import { createEffect, createSignal, Show, onCleanup, untrack } from "solid-js"
import { inLoop } from "../domain/model"
import type { View } from "../controller"
import { Icon } from "../visuals"
import { Architecture } from "./Architecture"
import { Cards } from "./LayerView"
import { Formula } from "./Formula"
import { FormulaLegend } from "./FormulaLegend"
import { AttentionDetails } from "./AttentionDetails"
import { Inspector } from "./Inspector"
import { button, cn, iconButton } from "./styles"

function ModuleBody(p: View) {
  // WebKit can clamp scrollTop to zero while the keyed content is replaced.
  let body!: HTMLDivElement,
    offset = 0
  createEffect(p.c.step, () => {
    body.scrollTop = offset
  })
  createEffect(
    () => p.c.expanded(),
    () => {
      offset = 0
      body.scrollTop = 0
    },
  )
  // Cards use the toolbar width while the scrollbar occupies the page margin.
  return (
    <div
      ref={body}
      onScroll={() => (offset = body.scrollTop)}
      class="moduleBody min-w-0 sm:-mr-3.5 sm:scroll-surface sm:scroll-stable sm:overflow-y-auto sm:overscroll-contain sm:[overflow-anchor:none] xl:-mr-5 xl:pr-1 max-sm:[&_:is(a,button,summary,input)]:scroll-mt-14"
    >
      <Show when={p.c.step()} keyed>
        {(_step) => {
          // New contexts create new Step objects, so the keyed block owns this snapshot.
          const ctx = untrack(p.c.context)
          return <ModuleContent c={p.c} ctx={ctx} />
        }}
      </Show>
    </div>
  )
}

function ModuleContent(p: View) {
  const { c } = p
  return (
    <div
      data-tab-content
      class="grid min-w-0 auto-rows-max content-start gap-2.5 pb-1 sm:w-[100cqw] sm:max-w-full @min-[860px]:grid-cols-[minmax(0,1.5fr)_minmax(330px,1fr)] @min-[860px]:items-start"
    >
      <div class="modulePanel grid min-w-0 gap-2.5">
        <Cards {...p} />
        <div
          class={cn(
            "equationPanel scroll-surface overflow-x-auto rounded-lg border border-line bg-paper px-4 pt-4 pb-3 text-[clamp(13px,3.4cqw,21px)]",
            c.step().part === "mhc" &&
              p.ctx.m.streams > 1 &&
              "grid min-h-[164px] grid-cols-1 grid-rows-[1fr_auto] items-center pt-3 pb-2.5",
          )}
        >
          <Formula
            tex={
              c.step().id === "memory" && !p.ctx.l.ple && !c.route.mask
                ? maskedMemoryFormula(!!p.ctx.m.hy4)
                : c.step().id === "attn" && inLoop(p.ctx.m, p.ctx.l) && !c.route.path
                  ? "y_1=\\operatorname{Attn}(Q_1,K_1[\\mathcal I],V_1[\\mathcal I])"
                  : c.step().formula
            }
            display
          />
          <FormulaLegend {...p} />
        </div>
      </div>
      <Inspector {...p} />
      <AttentionDetails {...p} />
    </div>
  )
}

export function LayerWorkspace(p: View) {
  const { c } = p
  let root!: HTMLDivElement
  const [size, setSize] = createSignal(46)
  const { expanded, setExpanded: expand } = c
  const open = () => c.route.view === "module"
  const index = () => p.ctx.steps.indexOf(c.step())
  const move = (offset: number) => {
    const next = p.ctx.steps[index() + offset]
    if (next) c.show(next.id)
  }
  const resize = (value: number) => setSize(Math.round(Math.min(64, Math.max(36, value))))
  function close() {
    const target = root.querySelector<SVGGElement>('[data-step="' + c.step().id + '"]')
    c.jump(p.ctx.l)
    requestAnimationFrame(() => target?.focus({ preventScroll: true }))
  }
  function shortcuts(e: KeyboardEvent) {
    if (
      e.metaKey ||
      e.ctrlKey ||
      e.altKey ||
      e.shiftKey ||
      e.defaultPrevented ||
      e.isComposing ||
      !open() ||
      c.route.op ||
      document.querySelector('dialog[open],.modelPopup,.choicePopup,[data-fullscreen="true"]')
    )
      return
    if (e.key === "Escape") return close()
    if (
      e.target instanceof Element &&
      e.target.closest(
        'input,textarea,select,[contenteditable],[role="separator"],[role="slider"],[role="combobox"],[role="tablist"]',
      )
    )
      return
    const delta =
      e.key === "ArrowLeft" || e.key === "[" ? -1 : e.key === "ArrowRight" || e.key === "]" ? 1 : 0
    if (!delta) return
    e.preventDefault()
    move(delta)
  }
  window.addEventListener("keydown", shortcuts)
  onCleanup(() => window.removeEventListener("keydown", shortcuts))
  return (
    <div ref={root} class="layerWorkspace relative flex min-w-0">
      <div class={cn("min-w-0 flex-1", open() && "max-sm:hidden", open() && expanded() && "hidden")}>
        <Architecture {...p} overview={false} />
      </div>
      <Show when={open()}>
        {!expanded() && (
          <div
            role="separator"
            tabindex="0"
            aria-orientation="vertical"
            aria-label="调整详情宽度"
            aria-valuenow={size()}
            aria-valuemin={36}
            aria-valuemax={64}
            class="hidden w-3.5 cursor-col-resize touch-none items-center justify-center rounded-lg before:h-12 before:w-1 before:rounded-full before:bg-line-strong before:transition-colors hover:before:bg-primary focus-visible:before:bg-primary sm:flex"
            onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
            onPointerMove={(e) => {
              if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                const b = root.getBoundingClientRect()
                resize((100 * (b.right - e.clientX)) / b.width)
              }
            }}
            onKeyDown={(e) => {
              if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
                e.preventDefault()
                resize(size() + (e.key === "ArrowLeft" ? 2 : -2))
              }
            }}
            onDblClick={() => resize(46)}
          />
        )}
        <section
          aria-label="模块详情"
          class={cn(
            "detail @container flex h-[max(530px,100dvh-135px)] w-full min-w-0 flex-col gap-2 max-sm:h-auto",
            !expanded() && "sm:w-[clamp(350px,var(--pane),calc(100%-304px))]",
          )}
          style={{ "--pane": size() + "%" }}
        >
          <div class="flex items-center gap-1 rounded-lg border border-line bg-paper px-1.5 py-1 whitespace-nowrap max-sm:sticky max-sm:top-0 max-sm:z-10 @max-[410px]:gap-0 @max-[410px]:px-1 @max-[410px]:[&>button]:w-7 @max-[410px]:[&>div>button]:px-1.5 @max-[345px]:[&>div>button]:px-0.5">
            <button
              class={iconButton}
              disabled={index() === 0}
              aria-label="上一个模块"
              title="上一个模块（左方向键）"
              aria-keyshortcuts="ArrowLeft ["
              onClick={() => move(-1)}
            >
              <Icon name="back" />
            </button>
            <span class="px-1 text-caption font-medium text-soft tabular-nums">
              <span class="@max-[345px]:sr-only">模块 </span>
              {index() + 1} / {p.ctx.steps.length}
            </span>
            <button
              class={iconButton}
              disabled={index() === p.ctx.steps.length - 1}
              aria-label="下一个模块"
              title="下一个模块（右方向键）"
              aria-keyshortcuts="ArrowRight ]"
              onClick={() => move(1)}
            >
              <Icon name="next" />
            </button>
            <div class="ml-auto flex items-center gap-1">
              {c.step().id === "attn" && !p.ctx.l.draft && (
                <button class={cn(button, "text-primary")} onClick={() => c.openLab()}>
                  原理推演
                </button>
              )}
              <button
                class={cn(button, "openGraph text-primary")}
                onClick={() => c.update({ op: c.route.sourceOp || "root" })}
              >
                <span class="@max-[345px]:hidden">
                  <Icon name="graph" />
                </span>
                算子图
              </button>
            </div>
            <button
              class={cn(iconButton, "max-sm:hidden")}
              aria-label={expanded() ? "恢复分栏" : "展开详情"}
              title={expanded() ? "恢复分栏" : "展开详情"}
              onClick={() => expand(!expanded())}
            >
              <Icon name={expanded() ? "collapse" : "expand"} />
            </button>
            <button class={iconButton} aria-label="关闭详情" title="关闭详情 (Esc)" onClick={close}>
              <Icon name="close" />
            </button>
          </div>
          <Show when={c.step().part === "mhc" ? p.ctx : c.step()} keyed>
            {(_group) => <ModuleBody {...p} />}
          </Show>
        </section>
      </Show>
    </div>
  )
}
