import { Popover } from "@kobalte/core/popover"
import { createMemo, createSignal, For, Show } from "solid-js"
import type { Controller } from "../controller"
import { contextLabel, entries, groups, sorted, type Entry } from "../domain/catalog"
import { pressed } from "../domain/model"
import { parameters, weightLabel } from "../domain/parameters"
import { Icon } from "../visuals"
import { cn, inputStyle, primaryButton, subtleButton, wrap } from "./styles"
import { isSpecialResidual, layerStripColor, linearAttentions } from "./tokens"

const byId = new Map(sorted.map((e) => [e.m.id, e]))
const maxLayers = Math.max(...entries.map((e) => e.m.layers.length))

const actionSize = "h-9 w-[6.5rem] shrink-0 px-2"

const comparisons = [
  {
    title: "GLM 5.1 → 5.4 版本演进",
    note: "索引复用、量化变更与双轮循环权重",
    ids: ["glm51", "glm52", "glm53", "glm54"],
    mode: "specs" as const,
    diff: true,
    step: "attn" as const,
  },
  {
    title: "1M 上下文的注意力机制",
    note: "对比 CSA2、KDA/DSA、Loop 与 IndexPool 四条路线",
    ids: ["dsv41", "kimi-k31-pro", "glm54", "hy41-flash"],
    mode: "specs" as const,
    diff: false,
    step: "attn" as const,
  },
  {
    title: "Kimi 与混元的潜空间专家",
    note: "单层 LatentMoE 投影与路由算子对照",
    ids: ["kimi-k31-pro", "hy41-flash"],
    mode: "layers" as const,
    diff: false,
    step: "ffn" as const,
    layers: [1, 1],
  },
]

function Topics(p: { c: Controller }) {
  return (
    <Popover placement="bottom-end" gutter={6}>
      <Popover.Trigger class={cn(subtleButton, actionSize)}>
        探索专题 <Icon name="chevronDown" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          aria-label="探索专题"
          class="choicePopup z-50 grid max-h-[75dvh] w-[min(340px,92vw)] overflow-y-auto rounded-lg border border-line bg-paper p-2 text-ui shadow-lg"
        >
          <For each={comparisons.filter((v) => v.ids.every((id) => byId.has(id)))}>
            {(preset) => (
              <button
                type="button"
                class="rounded-md px-3 py-2 text-left font-medium hover:bg-surface-hover"
                onClick={() =>
                  p.c.compare({
                    items: preset.ids.map((id, idx) => ({ id, layer: preset.layers?.[idx] ?? 0 })),
                    mode: preset.mode,
                    diff: preset.diff,
                    step: preset.step,
                  })
                }
              >
                {preset.title}
                <span class="mt-0.5 block text-caption font-normal text-soft">{preset.note}</span>
              </button>
            )}
          </For>
          <div class="mt-2 grid border-t border-line pt-2 text-caption text-primary [&>a]:rounded-md [&>a]:px-3 [&>a]:py-2 [&>a:hover]:bg-surface-hover">
            <a href="#/glm54?focus=27">GLM-5.4 循环层</a>
            <a href="#/kimi-k31-pro?focus=27">Kimi-K3.1 AttnRes</a>
            <a href="#/dsv41/layer/14/read?op=root">DeepSeek-V4.1 L14 mHC 算子图</a>
          </div>
        </Popover.Content>
      </Popover.Portal>
    </Popover>
  )
}

const columns =
  "grid items-center gap-x-5 px-2 lg:grid-cols-[minmax(240px,1.1fr)_minmax(220px,1.35fr)_minmax(140px,1fr)_4ch_8ch_8ch_13ch]"

function LayerStrip(p: { e: Entry }) {
  return (
    <svg class="h-5 w-full" viewBox={`0 0 ${maxLayers * 4} 20`} preserveAspectRatio="none" aria-hidden="true">
      <For each={p.e.m.layers}>
        {(l) => (
          <g transform={`translate(${l.index * 4} 0)`}>
            <rect
              y={linearAttentions.has(l.attention) ? 10 : 5}
              width="3"
              height={linearAttentions.has(l.attention) ? 8 : 13}
              fill={layerStripColor(l.attention)}
            />
            <Show when={l.memory || l.ple}>
              <rect width="3" height="3" fill="var(--color-mech-engram)" />
            </Show>
          </g>
        )}
      </For>
    </svg>
  )
}

function ModelRow(p: { e: Entry; c: Controller }) {
  const e = p.e
  const m = e.m
  const highlights = [
    e.kinds.join(" / "),
    isSpecialResidual(e.residual) ? e.residual : "",
    e.mechanisms[0],
  ].filter(Boolean)
  return (
    <a
      href={"#/" + m.id}
      data-home-model={m.id}
      onClick={(ev) => {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return
        ev.preventDefault()
        p.c.overview(m)
      }}
      class={cn(
        columns,
        "group min-h-14 gap-y-1.5 border-b border-line-subtle py-3 text-right text-caption text-body transition-colors hover:bg-surface-subtle focus-visible:bg-primary-soft max-lg:grid-cols-[minmax(0,1fr)_auto_auto] max-lg:gap-x-3 max-sm:px-1",
      )}
    >
      <span class="text-left text-subhead font-semibold tracking-[-0.014em] wrap-anywhere text-ink group-hover:text-primary max-lg:col-span-2">
        {e.label}
      </span>
      <span class="max-lg:order-3 max-lg:col-span-2">
        <LayerStrip e={e} />
      </span>
      <span class="text-left text-pretty max-lg:order-5">{highlights.join(" · ")}</span>
      <span class="font-mono max-lg:order-4 max-lg:text-soft">
        {m.layers.length}
        <span class="lg:hidden"> 层</span>
      </span>
      <span class="font-mono max-lg:order-6 max-lg:text-soft">
        <span class="lg:hidden">d </span>
        {m.dim}
      </span>
      <span class="font-mono max-lg:order-7 max-lg:text-soft">{contextLabel(m.context)}</span>
      <span class="font-mono whitespace-nowrap text-ink">{weightLabel(parameters(m).total)}</span>
    </a>
  )
}

export function Home(p: { c: Controller }) {
  const c = p.c
  const [query, setQuery] = createSignal("")
  const [family, setFamily] = createSignal("")

  const filtered = createMemo(() => {
    const terms = query().trim().toLowerCase().split(/\s+/).filter(Boolean)
    return sorted.filter(
      (e) => (!family() || e.family === family()) && terms.every((t) => e.text.includes(t)),
    )
  })
  function reset() {
    setQuery("")
    setFamily("")
  }

  return (
    <main class={cn(wrap, "homePage pt-9 pb-12 max-sm:pt-5")}>
      <div class="flex flex-wrap items-center gap-x-2 gap-y-4">
        <div class="flex items-baseline gap-3">
          <h1 class="text-[32px] leading-[1.12] font-semibold tracking-[-0.032em] max-sm:text-[26px]">
            模型索引
          </h1>
          <output aria-label="匹配模型数" class="font-mono text-heading text-soft">
            {filtered().length}
          </output>
        </div>
        <form
          class="ml-auto flex w-full items-center gap-2 max-sm:order-last sm:max-w-[min(460px,55%)]"
          onSubmit={(ev) => {
            ev.preventDefault()
            const first = filtered()[0]
            if (first) c.overview(first.m)
          }}
        >
          <label class="relative min-w-0 flex-1">
            <span class="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-soft">
              <Icon name="search" />
            </span>
            <input
              type="search"
              value={query()}
              aria-label="搜索全部模型或机制"
              placeholder="搜索模型或机制"
              class={cn(inputStyle, "h-9 w-full pl-9")}
              onInput={(ev) => setQuery(ev.currentTarget.value)}
            />
          </label>
          <button
            type="submit"
            class={cn(primaryButton, actionSize)}
            disabled={!filtered().length}
            title={filtered()[0]?.label}
          >
            进入模型全景
          </button>
        </form>
        <div class="ml-auto flex sm:ml-0">
          <Topics c={c} />
        </div>
      </div>
      <div class="mt-6 flex flex-wrap items-center gap-x-5 border-b border-line max-sm:mt-3">
        <div
          class="flex flex-wrap gap-x-6 max-sm:w-full max-sm:justify-between max-sm:gap-x-1"
          role="group"
          aria-label="按模型系列筛选"
        >
          <For each={["", ...groups]}>
            {(f) => (
              <button
                type="button"
                aria-pressed={pressed(family() === f)}
                onClick={() => setFamily(f)}
                class="-mb-px border-b-2 border-transparent py-3 text-ui font-medium text-soft hover:text-ink aria-pressed:border-primary aria-pressed:font-semibold aria-pressed:text-primary max-sm:text-caption"
              >
                {f || "全部"}
              </button>
            )}
          </For>
        </div>
        <Show when={query() || family()}>
          <button
            type="button"
            class="py-2 text-caption font-medium text-primary hover:underline"
            onClick={reset}
          >
            重置筛选
          </button>
        </Show>
        <div class="ml-auto flex flex-wrap items-center gap-x-4 gap-y-1 py-2 text-caption text-soft max-sm:gap-x-2.5">
          <span class="inline-flex items-center gap-1.5">
            <span class="h-3 w-1.5 bg-mech-attn" />
            全局 / 稀疏
          </span>
          <span class="inline-flex items-center gap-1.5">
            <span class="h-2 w-1.5 bg-mech-linear" />
            线性 / 滑窗
          </span>
          <span class="inline-flex items-center gap-1.5">
            <span class="size-1.5 bg-mech-engram" />
            Engram / PLE
          </span>
        </div>
      </div>

      <section aria-label="模型索引">
        <Show
          when={filtered().length}
          fallback={<p class="py-12 text-center text-ui text-soft">未找到匹配的模型</p>}
        >
          <div
            class={cn(
              columns,
              "border-b border-line-subtle py-3 text-right text-caption text-soft max-lg:hidden",
            )}
          >
            <span class="text-left">模型</span>
            <span class="text-left">层序列</span>
            <span class="text-left">架构特征</span>
            <span>层数</span>
            <span>隐藏维度</span>
            <span>上下文</span>
            <span>总参数</span>
          </div>
          <For each={filtered()}>{(e) => <ModelRow e={e} c={c} />}</For>
        </Show>
      </section>
    </main>
  )
}
