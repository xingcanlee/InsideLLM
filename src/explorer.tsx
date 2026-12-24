import { LayerWorkspace } from "./ui/LayerWorkspace"
import { cn, wrap, iconButton } from "./ui/styles"
import { ModelPicker } from "./ui/ModelPicker"
import { Show } from "solid-js"
import { createExplorer, type Controller, type View } from "./controller"
import { pressed, tracks, type Layer } from "./domain/model"
import { Icon } from "./visuals"
import { LayerPicker } from "./ui/LayerPicker"
import { Architecture } from "./ui/Architecture"
import { Formula } from "./ui/Formula"
import { Operators } from "./ui/Operators"

function Switcher(p: { c: Controller }) {
  const c = p.c
  return (
    <header class="border-b border-line bg-white">
      <div class={cn(wrap, "bar flex h-[54px] items-center max-sm:h-13 max-sm:gap-2")}>
        <button
          aria-label="回到模型全景"
          onClick={() => {
            c.setHighlight("全部")
            c.overview()
          }}
          class="logo flex shrink-0 items-center gap-2 text-[21px] font-[750] tracking-[-.95px] max-sm:gap-1 max-sm:text-base max-sm:[&>svg]:w-[22px]"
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
        <ModelPicker c={c} />
        <div class="controls ml-auto flex items-center">
          {c.status() && (
            <output class="toast pointer-events-none mr-3 text-xs font-medium text-primary max-lg:sr-only">
              {c.status()}
            </output>
          )}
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
                <path stroke="#078277" stroke-width="2.4" d="M3 12L9 18L21 5" />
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

function Navigator(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route
  const list = [...m.layers, ...m.draft],
    position = list.indexOf(l)
  const pick = (layer: Layer) => c.jump(layer)
  const overview = () => r.view === "model"
  return (
    <div class="crumbs flex min-h-[60px] items-center gap-2.5 text-[15px] font-semibold max-lg:flex-wrap max-lg:py-2.5 max-sm:min-h-13 max-sm:gap-1.5 max-sm:text-[13px] [&>svg]:text-slate-400">
      <button
        class="homeMap order-[-2] flex items-center gap-2 text-primary enabled:hover:underline disabled:text-ink disabled:opacity-100"
        disabled={overview()}
        onClick={() => c.overview()}
      >
        <Icon name="map" />
        模型全景
      </button>
      {r.view === "module" && <Icon name="next" />}
      {r.view === "module" ? (
        <>
          <button class="layerBack text-primary hover:underline" onClick={() => c.jump(l)}>
            {l.draft ? "Stage " : "Layer "}
            {l.index}
          </button>
          <Icon name="next" />
          <span aria-current="page" class="text-ink">
            {c.step().name}
          </span>
        </>
      ) : (
        <div class={cn("layerPicker flex items-center gap-1", overview() ? "ml-auto" : "ml-3 max-sm:ml-0")}>
          {!overview() && (
            <button
              class={iconButton}
              aria-label="上一层"
              disabled={position <= 0}
              onClick={() => pick(list[position - 1])}
            >
              <Icon name="back" />
            </button>
          )}
          <LayerPicker {...p} />
          {!overview() && (
            <button
              class={iconButton}
              aria-label="下一层"
              disabled={position === list.length - 1}
              onClick={() => pick(list[position + 1])}
            >
              <Icon name="next" />
            </button>
          )}
        </div>
      )}
      {overview() ? (
        <span class="overviewStats -order-1 flex items-center gap-4.5 text-[13px] font-medium text-soft before:h-4.5 before:w-px before:bg-line max-sm:hidden">
          <span>
            {m.layers.length} 主干层
            {m.loop && ` · ${m.layers.length + m.loop.length * (m.loop.cycles - 1)} 次执行`}
            {m.spark && ` · ${m.draft.length} DSpark 阶段`}
          </span>
          <span title="每个 Token 的隐藏向量宽度">
            <Formula tex={`d = ${m.dim}`} />
          </span>
          <span title="并行传递的残差向量数">
            {m.kimi ? `AttnRes · 每 ${m.kimi.block} 层一块` : `${m.streams} 路残差流`}
          </span>
          {(m.loop || m.kimi || m.hy4 || m.modelType === "kimi_k2") && <span>仅文本主干</span>}
          {m.checkpoint && (
            <span title={`仅展示文本主干，未展开 ${m.checkpoint.visionLayers} 层视觉编码器`}>仅文本主干</span>
          )}
        </span>
      ) : (
        l.draft && (
          <div class="phase ml-auto flex items-center rounded-lg bg-slate-200/80 p-[3px]">
            {(["prefill", "decode"] as const).map((mode) => (
              <button
                class="rounded-md px-2.5 py-1 text-xs font-[550] text-soft aria-pressed:bg-white aria-pressed:text-ink aria-pressed:shadow-sm"
                aria-pressed={pressed(phase === mode)}
                onClick={() => c.jump(l, r.view === "module" ? r.step : undefined, m, mode)}
              >
                {mode === "decode" ? "Decode" : "Prefill"}
              </button>
            ))}
          </div>
        )
      )}
    </div>
  )
}

function MainView(p: View) {
  const { c } = p
  return (
    <main class={wrap}>
      <Navigator {...p} />
      {c.status() && c.status() !== "链接已复制" && (
        <div
          class="mb-2 rounded-md bg-blue-50 p-2 text-center text-xs text-primary lg:hidden"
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
      <Show when={c.context()} keyed>
        {(ctx) => <MainView c={c} ctx={ctx} />}
      </Show>
    </div>
  )
}
