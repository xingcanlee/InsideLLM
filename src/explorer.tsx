import { parameters, weightLabel } from "./domain/parameters"
import { entryById } from "./domain/catalog"
import { button, cn, iconButton, segmented, segmentedItem, wrap } from "./ui/styles"
import { createTheme } from "./ui/theme"
import { ModelPicker } from "./ui/ModelPicker"
import { Popover } from "@kobalte/core/popover"
import { createSignal, For, Show, lazy, Loading, Errored, onCleanup } from "solid-js"
import { createExplorer, type Controller, type View } from "./controller"
import { pressed } from "./domain/model"
import { Icon } from "./visuals"
import { Home } from "./ui/Home"
import { LayerPicker } from "./ui/LayerPicker"
import { Architecture } from "./ui/Architecture"
const AttentionLab = lazy(() => import("./ui/attention-lab/AttentionLab"), { export: "AttentionLab" })
const Compare = lazy(() => import("./ui/Compare"), { export: "Compare" })
const LayerWorkspace = lazy(() => import("./ui/LayerWorkspace"), { export: "LayerWorkspace" })
const Operators = lazy(() => import("./ui/Operators"), { export: "Operators" })

function start(c: Controller, mode: "matrix" | "specs") {
  const selection = c.reference()
  c.compare({
    items: selection ? [{ id: selection.m.id, layer: selection.l.index }] : [],
    mode,
    diff: false,
    step: "attn",
  })
}

const repository = "https://github.com/xingcanlee/InsideLLM"

function GitHubIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.7c-2.78.6-3.37-1.34-3.37-1.34-.45-1.15-1.11-1.46-1.11-1.46-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.89 1.52 2.34 1.08 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.56-1.11-4.56-4.95 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02a9.5 9.5 0 0 1 5 0c1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.85-2.34 4.7-4.57 4.95.36.31.68.92.68 1.85v2.74c0 .27.18.58.69.48A10 10 0 0 0 12 2Z" />
    </svg>
  )
}

const directCount = 2
const destinations = [
  { view: "lab", label: "Attention 原理", icon: "attention", open: (c: Controller) => c.openLab() },
  { view: "compare", label: "架构对比", icon: "compare", open: (c: Controller) => start(c, "matrix") },
] as const

function Destinations(p: { c: Controller; menu?: boolean; close?: () => void }) {
  return (
    <div
      role="navigation"
      aria-label="探索视图"
      class={p.menu ? "grid gap-1" : "flex items-center gap-1 max-md:hidden"}
    >
      <For each={p.menu ? destinations : destinations.slice(0, directCount)}>
        {(item, i) => {
          const active = () => p.c.route.view === item.view
          const returning = () => item.view === "compare" && !active() && !!p.c.comparisonOrigin()
          return (
            <button
              type="button"
              aria-label={returning() ? "返回架构对比" : item.label}
              aria-current={active() ? "page" : undefined}
              class={cn(
                button,
                "h-[34px] shrink-0 border-transparent px-2.5 whitespace-nowrap hover:border-transparent",
                p.menu && "h-10 justify-start text-ui",
                p.menu && i() < directCount && "md:hidden",
                active() && "bg-primary-soft text-primary",
              )}
              onClick={() => {
                p.close?.()
                if (returning()) p.c.resumeComparison()
                else if (!active()) item.open(p.c)
                else if (item.view === "compare" && p.c.route.comparison?.mode !== "matrix")
                  p.c.compare({ ...p.c.route.comparison!, mode: "matrix" })
              }}
            >
              <Icon name={item.icon} />
              {returning() ? "返回架构对比" : item.label}
            </button>
          )
        }}
      </For>
    </div>
  )
}

function CompactNavigation(p: { c: Controller }) {
  const [open, setOpen] = createSignal(false)
  return (
    <Popover open={open()} onOpenChange={setOpen} placement="bottom-end" gutter={6}>
      <Popover.Trigger
        class={cn(
          button,
          "h-[34px] shrink-0 gap-0.5 border-transparent px-1.5",
          destinations.length <= directCount && "md:hidden",
        )}
        aria-label="打开导航"
      >
        <span class="md:hidden">导航</span>
        <span class="max-md:hidden">更多</span> <Icon name="chevronDown" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          aria-label="导航"
          class="choicePopup z-50 min-w-40 rounded-lg border border-line bg-paper p-1.5 shadow-lg"
        >
          <Destinations c={p.c} menu close={() => setOpen(false)} />
          <div class="mt-1 border-t border-line pt-1 sm:hidden">
            <a
              href={repository}
              target="_blank"
              rel="noopener noreferrer"
              class={cn(
                button,
                "h-10 w-full justify-start border-transparent px-2.5 text-ui hover:border-transparent",
              )}
              onClick={() => setOpen(false)}
            >
              <GitHubIcon />
              GitHub 仓库
              <span class="ml-auto text-soft" aria-hidden="true">
                ↗
              </span>
            </a>
          </div>
        </Popover.Content>
      </Popover.Portal>
    </Popover>
  )
}

function Switcher(p: { c: Controller }) {
  const c = p.c
  const theme = createTheme()
  onCleanup(theme.cleanup)
  return (
    <header class="relative z-20 border-b border-line bg-paper">
      <div class={cn(wrap, "bar flex h-[54px] items-center max-sm:h-13 max-sm:gap-2")}>
        <button
          aria-label="回到首页"
          onClick={() => c.home()}
          class="logo flex shrink-0 items-center gap-2 text-[20px] font-semibold tracking-[-0.03em] text-ink max-sm:gap-1.5 max-sm:text-heading"
        >
          <span aria-hidden="true" class="brandMark size-7 bg-primary max-sm:size-6" />
          <span
            class={cn(
              c.route.view !== "lab" &&
                (c.route.view === "home" ? "max-[360px]:sr-only" : "max-[480px]:sr-only"),
            )}
          >
            Inside<span class="text-primary">LLM</span>
          </span>
        </button>
        <Show
          when={!c.route.comparison}
          fallback={
            <button
              class={cn(
                button,
                "ml-4 h-[34px] shrink-0 bg-surface-subtle px-2.5 text-caption max-sm:ml-1 max-sm:px-2",
              )}
              onClick={() => (c.comparisonModel() ? c.overview(c.comparisonModel()) : c.home())}
            >
              <Icon name="back" />
              {c.comparisonModel() ? "返回模型全景" : "返回首页"}
            </button>
          }
        >
          <Show when={c.route.view !== "lab"}>
            <ModelPicker c={c} />
          </Show>
        </Show>
        <div class="ml-auto flex shrink-0 items-center">
          <CompactNavigation c={c} />
          <div class="controls flex items-center gap-0.5">
            {c.status() && (
              <output class="toast pointer-events-none mr-3 text-caption font-medium text-soft max-lg:fixed max-lg:inset-x-3 max-lg:top-14 max-lg:z-50 max-lg:mx-auto max-lg:w-fit max-lg:rounded-md max-lg:border max-lg:border-line max-lg:bg-paper max-lg:px-3 max-lg:py-2 max-lg:shadow-md">
                {c.status()}
              </output>
            )}
            <Destinations c={c} />
            <span class="mx-1.5 h-4 w-px bg-line max-sm:mx-1" aria-hidden="true" />
            <button
              class={cn(iconButton, "max-sm:w-6")}
              aria-label="切换主题"
              title={theme.resolved() === "dark" ? "切换到浅色模式" : "切换到深色模式"}
              onClick={theme.toggle}
            >
              <Icon name={theme.resolved() === "dark" ? "sun" : "moon"} />
            </button>
            <button
              class={cn(iconButton, "max-sm:w-6")}
              title="复制当前视图链接"
              aria-label="复制链接"
              onClick={c.copy}
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="1.8"
              >
                {c.status() === "链接已复制" ? (
                  <path
                    class="text-status-ok-fg"
                    stroke="currentColor"
                    stroke-width="2.4"
                    stroke-linecap="round"
                    stroke-linejoin="round"
                    d="M3 12L9 18L21 5"
                  />
                ) : (
                  <>
                    <rect x="8" y="8" width="13" height="13" rx="2" />
                    <path d="M15 5V4Q15 2 13 2H4Q2 2 2 4V13Q2 15 4 15H5" />
                  </>
                )}
              </svg>
            </button>
            <a
              href={repository}
              target="_blank"
              rel="noopener noreferrer"
              title="查看 GitHub 仓库"
              aria-label="GitHub 仓库"
              class={cn(iconButton, "hover:bg-surface-hover hover:text-ink max-sm:hidden")}
            >
              <GitHubIcon />
            </a>
          </div>
        </div>
      </div>
    </header>
  )
}

function ParameterSummary(p: View) {
  const weights = parameters(p.ctx.m)
  return (
    <span class="max-lg:hidden" title={weights.scope}>
      总参数 {weightLabel(weights.total)} / 激活 {weightLabel(weights.active)}
    </span>
  )
}
function Navigator(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route
  const list = [...m.layers, ...m.draft],
    position = list.indexOf(l)
  const meta = entryById.get(m.id)!
  const pick = c.selectLayer
  const overview = () => r.view === "model"
  const mapLabel =
    "homeMap order-[-2] inline-flex items-center gap-1.5 py-1 [font-family:var(--cjk)] [&>svg]:size-4.5"
  const MapTitle = () => (
    <>
      <Icon name="map" />
      <span>模型全景</span>
    </>
  )
  return (
    <div class="crumbs flex min-h-[58px] items-center gap-2.5 text-subhead font-semibold max-lg:flex-wrap max-lg:py-2.5 max-sm:min-h-13 max-sm:gap-1.5 max-sm:text-ui [&>svg]:text-faint">
      {overview() ? (
        <h1 class={cn(mapLabel, "text-ink")}>
          <MapTitle />
        </h1>
      ) : (
        <button
          class={cn(mapLabel, "rounded-lg px-1.5 text-primary hover:bg-primary-soft")}
          onClick={() => c.overview()}
        >
          <MapTitle />
        </button>
      )}
      <div
        class={cn(
          "layerPicker flex items-center gap-2 max-sm:gap-1",
          overview() ? "ml-auto" : "ml-3 max-sm:ml-0",
        )}
      >
        {overview() && (
          <button
            onClick={() => start(c, "specs")}
            class={cn(
              button,
              "h-[34px] shrink-0 px-2.5 text-ui whitespace-nowrap max-sm:px-2 max-sm:text-caption",
            )}
            aria-label="模型规格"
          >
            <svg
              aria-hidden="true"
              width="14"
              height="14"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              stroke-width="1.7"
              class="text-soft"
            >
              <path d="M4 5.5h12M4 10h12M4 14.5h8" stroke-linecap="round" />
            </svg>
            模型规格
          </button>
        )}
        {!overview() && (
          <button
            class={cn(iconButton, "max-sm:w-6")}
            aria-label="上一层"
            title={l.draft ? "上一阶段" : "上一层"}
            disabled={position <= 0}
            onClick={() => pick(list[position - 1])}
          >
            <Icon name="back" />
          </button>
        )}
        <LayerPicker {...p} />
        {!overview() && (
          <button
            class={cn(iconButton, "max-sm:w-6")}
            aria-label="下一层"
            title={l.draft ? "下一阶段" : "下一层"}
            disabled={position === list.length - 1}
            onClick={() => pick(list[position + 1])}
          >
            <Icon name="next" />
          </button>
        )}
      </div>
      {r.view === "module" && (
        <>
          <span aria-current="page" class="min-w-0 border-l border-line pl-3 text-ink max-sm:pl-2">
            {c.step().name}
          </span>
        </>
      )}
      {overview() ? (
        <div class="overviewStats -order-1 flex items-center gap-2 border-l border-line pl-3 text-caption font-medium text-soft max-sm:hidden">
          <span>
            {m.layers.length} 物理层{m.loop && " · 等效 " + meta.executions + " 层"}
            {m.spark && " · " + m.draft.length + " DSpark"}
          </span>
          <span class="text-line-strong" aria-hidden="true">
            ·
          </span>
          <span>d = {m.dim}</span>
          <span class="text-line-strong max-lg:hidden" aria-hidden="true">
            ·
          </span>
          <ParameterSummary {...p} />
        </div>
      ) : l.draft ? (
        <div class={cn(segmented, "phase ml-auto")}>
          {(["prefill", "decode"] as const).map((mode) => (
            <button
              class={segmentedItem}
              aria-pressed={pressed(phase === mode)}
              onClick={() => c.jump(l, r.view === "module" ? r.step : undefined, m, mode)}
            >
              {mode === "decode" ? "Decode" : "Prefill"}
            </button>
          ))}
        </div>
      ) : (
        r.view === "layer" && (
          <button
            class={cn(button, "ml-auto h-[34px] shrink-0 px-2.5 text-caption text-primary max-sm:px-2")}
            onClick={() => c.openLab()}
          >
            <Icon name="attention" />
            原理推演
          </button>
        )
      )}
    </div>
  )
}

function MainView(p: View) {
  const { c } = p
  return (
    <main class={wrap}>
      <Show keyed when={p.ctx}>
        {(ctx) => <Navigator c={c} ctx={ctx} />}
      </Show>
      <Show keyed when={c.route.view === "model" ? "model" : "layer"}>
        {(view) =>
          view === "model" ? (
            <Show keyed when={p.ctx}>
              {(ctx) => <Architecture c={c} ctx={ctx} overview />}
            </Show>
          ) : (
            <LayerWorkspace {...p} />
          )
        }
      </Show>
      <Show keyed when={c.route.op ? c.step() : null}>
        {(_step) => <Operators {...p} />}
      </Show>
    </main>
  )
}
export function Explorer() {
  const c = createExplorer()
  return (
    <div class="explorer min-h-dvh">
      <Switcher c={c} />
      <Show when={c.pending()}>
        <output class="pointer-events-none fixed inset-x-0 top-14 z-50 mx-auto w-fit border border-line bg-paper px-3 py-2 text-caption text-primary">
          正在加载视图…
        </output>
      </Show>
      <Errored
        fallback={
          <div role="alert" class="p-8 text-center">
            视图加载失败。
            <button class={button} onClick={() => location.reload()}>
              重新加载
            </button>
          </div>
        }
      >
        <Loading
          fallback={
            <p class="p-8 text-center text-soft" role="status">
              正在加载视图…
            </p>
          }
        >
          <Show when={c.route.view !== "home"} fallback={<Home c={c} />}>
            <Show when={!c.route.comparison} fallback={<Compare c={c} />}>
              <Show
                when={c.route.view !== "lab"}
                fallback={
                  <>
                    <AttentionLab c={c} />
                    <Show keyed when={c.route.op ? c.step() : null}>
                      {(_step) => <Operators c={c} ctx={c.context()} />}
                    </Show>
                  </>
                }
              >
                <Show when={c.model()} keyed>
                  {(_model) => <MainView c={c} ctx={c.context()} />}
                </Show>
              </Show>
            </Show>
          </Show>
        </Loading>
      </Errored>
    </div>
  )
}
