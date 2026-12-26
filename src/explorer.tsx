import { parameters, weightLabel } from "./domain/parameters"
import { entries } from "./domain/catalog"
import { button, cn, iconButton, segmented, segmentedItem, wrap } from "./ui/styles"
import { createTheme } from "./ui/theme"
import { ModelPicker } from "./ui/ModelPicker"
import { Show, lazy, Loading, Errored, onCleanup } from "solid-js"
import { createExplorer, type Controller, type View } from "./controller"
import { pressed, tracks } from "./domain/model"
import { Icon } from "./visuals"
import { Home } from "./ui/Home"
import { LayerPicker } from "./ui/LayerPicker"
import { Architecture } from "./ui/Architecture"
const AttentionLab = lazy(() => import("./ui/attention-lab/AttentionLab"), { export: "AttentionLab" })
const Compare = lazy(() => import("./ui/Compare"), { export: "Compare" })
const LayerWorkspace = lazy(() => import("./ui/LayerWorkspace"), { export: "LayerWorkspace" })
const Operators = lazy(() => import("./ui/Operators"), { export: "Operators" })

function start(c: Controller, mode: "matrix" | "specs") {
  c.compare({
    items: [{ id: c.model().id, layer: c.route.draft ? 0 : c.layer().index }],
    mode,
    diff: false,
    step: "attn",
  })
}

function Switcher(p: { c: Controller }) {
  const c = p.c
  const theme = createTheme()
  onCleanup(theme.cleanup)
  return (
    <header class="border-b border-line bg-paper/90 shadow-[0_1px_2px_rgb(15_23_42/0.03)] backdrop-blur-md">
      <div class={cn(wrap, "bar flex h-[54px] items-center max-sm:h-13 max-sm:gap-2")}>
        <button
          aria-label="回到首页"
          onClick={() => c.home()}
          class="logo flex shrink-0 items-center gap-2 text-[19px] font-bold tracking-[-0.02em] text-ink max-sm:gap-1 max-sm:text-subhead max-sm:[&>svg]:w-[22px]"
        >
          <svg width="28" height="30" viewBox="0 0 32 32" aria-hidden="true">
            {tracks.map((i) => (
              <path
                d={`M1 ${14 + i * 5}C15 ${14 + i * 5} 14 ${3 + i * 5} 31 ${3 + i * 5}`}
                stroke="var(--color-primary)"
                stroke-width="3"
                fill="none"
              />
            ))}
          </svg>
          LLMInside
        </button>
        <Show
          when={!c.route.comparison}
          fallback={
            <button
              class={cn(
                button,
                "ml-4 h-[34px] shrink-0 bg-surface-subtle px-2.5 text-caption max-sm:ml-1 max-sm:px-2",
              )}
              onClick={() => c.overview()}
            >
              <Icon name="back" />
              返回模型全景
            </button>
          }
        >
          <Show when={c.route.view !== "lab"}>
            <ModelPicker c={c} />
          </Show>
        </Show>
        <div class="controls ml-auto flex items-center gap-0.5">
          {c.status() && (
            <output class="toast pointer-events-none mr-3 text-caption font-medium text-soft max-lg:sr-only">
              {c.status()}
            </output>
          )}
          <Show when={!c.route.comparison}>
            <button
              class={cn(
                button,
                "h-[34px] shrink-0 px-2.5 text-caption max-sm:px-2",
                c.route.view === "lab" && "border-primary-border bg-primary-soft text-primary",
              )}
              aria-label="Attention 原理"
              aria-current={c.route.view === "lab" ? "page" : undefined}
              onClick={() => {
                if (c.route.view !== "lab") c.openLab()
              }}
            >
              <svg
                aria-hidden="true"
                width="15"
                height="15"
                viewBox="0 0 20 20"
                fill="none"
                stroke="currentColor"
                stroke-width="1.65"
                class={c.route.view === "lab" ? "text-primary" : "text-soft"}
              >
                <circle cx="5.5" cy="5.5" r="2.2" />
                <circle cx="14.5" cy="5.5" r="2.2" />
                <circle cx="10" cy="14.5" r="2.2" />
                <path d="M7.4 6.7l1.8 5.6M12.6 6.7l-1.8 5.6M7.7 5.5h4.6" />
              </svg>
              <span class="max-sm:hidden">Attention 原理</span>
            </button>
            <button
              class={cn(button, "h-[34px] shrink-0 px-2.5 text-caption max-sm:px-2")}
              aria-label="架构对比"
              onClick={() => start(c, "matrix")}
            >
              <svg
                aria-hidden="true"
                width="15"
                height="15"
                viewBox="0 0 20 20"
                fill="none"
                stroke="currentColor"
                stroke-width="1.65"
                class="text-soft"
              >
                <rect x="2.5" y="3.5" width="15" height="13" rx="2" />
                <path d="M10 3.5v13M2.5 8.5h15" />
              </svg>
              <span class="max-sm:hidden">架构对比</span>
            </button>
            <span class="mx-1.5 h-4 w-px bg-line max-sm:mx-1" aria-hidden="true" />
          </Show>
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
        </div>
      </div>
    </header>
  )
}

function ParameterSummary(p: View) {
  const weights = parameters(p.ctx.m)
  return (
    <span class="max-lg:hidden" title={weights.scope}>
      总参 {weightLabel(weights.total)} / 激活 {weightLabel(weights.active)}
    </span>
  )
}
function Navigator(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route
  const list = [...m.layers, ...m.draft],
    position = list.indexOf(l)
  const meta = entries.find((e) => e.m.id === m.id)!
  const pick = c.selectLayer
  const overview = () => r.view === "model"
  return (
    <div class="crumbs flex min-h-[58px] items-center gap-2.5 text-subhead font-semibold max-lg:flex-wrap max-lg:py-2.5 max-sm:min-h-13 max-sm:gap-1.5 max-sm:text-ui [&>svg]:text-faint">
      <button
        class="homeMap order-[-2] inline-flex items-center gap-1.5 rounded-lg px-1.5 py-1 text-primary enabled:hover:bg-primary-soft disabled:px-0 disabled:text-ink disabled:opacity-100"
        disabled={overview()}
        onClick={() => c.overview()}
      >
        <Icon name="map" />
        模型全景
      </button>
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
            {m.layers.length} 主干层{m.loop && " · " + meta.executions + " 次执行"}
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
            <svg
              aria-hidden="true"
              width="14"
              height="14"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              stroke-width="1.7"
            >
              <circle cx="5.5" cy="5.5" r="2.2" />
              <circle cx="14.5" cy="5.5" r="2.2" />
              <circle cx="10" cy="14.5" r="2.2" />
              <path d="M7.4 6.7l1.8 5.6M12.6 6.7l-1.8 5.6M7.7 5.5h4.6" />
            </svg>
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
      {c.status() && c.status() !== "链接已复制" && (
        <div
          class="mb-2 rounded-lg border border-line-subtle bg-surface-subtle p-2 text-center text-caption text-body lg:hidden"
          aria-hidden="true"
        >
          {c.status()}
        </div>
      )}
      <Show keyed when={c.route.view === "model" ? "model" : "layer"}>
        {(view) => (view === "model" ? <Architecture {...p} overview /> : <LayerWorkspace {...p} />)}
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
