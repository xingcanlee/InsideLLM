import { createMemo, createSignal, For, Show } from "solid-js"
import type { Controller } from "../controller"
import { contextLabel, entries, groups, sorted, type Entry } from "../domain/catalog"
import { pressed } from "../domain/model"
import { parameters, weightLabel } from "../domain/parameters"
import { Icon } from "../visuals"
import { button, cn, inputStyle, primaryButton, wrap } from "./styles"
import { isSpecialResidual, layerStripColor } from "./tokens"

const byId = new Map(sorted.map((e) => [e.m.id, e]))
const totalLayers = entries.reduce((sum, e) => sum + e.m.layers.length, 0)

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
    title: "1M 长上下文如何控显存",
    note: "对比 CSA2、KDA/DSA、Loop 与 IndexPool 四条路线",
    ids: ["dsv41", "kimi-k31-pro", "glm54", "hy41-flash"],
    mode: "specs" as const,
    diff: false,
    step: "attn" as const,
  },
  {
    title: "Kimi vs 混元潜空间专家",
    note: "单层 LatentMoE 投影与路由算子对照",
    ids: ["kimi-k31-pro", "hy41-flash"],
    mode: "layers" as const,
    diff: false,
    step: "ffn" as const,
    layers: [1, 1],
  },
]

function LayerHairline(p: { e: Entry }) {
  return (
    <div class="flex h-[3px] w-full gap-[0.5px] overflow-hidden bg-surface-subtle" aria-hidden="true">
      {p.e.m.layers.map((l) => (
        <span class="flex-1" style={{ background: layerStripColor(l.attention) }} />
      ))}
    </div>
  )
}

function ModelCard(p: { e: Entry; c: Controller }) {
  const { e, c } = p
  const m = e.m
  const weights = parameters(m)
  const highlights = [
    e.kinds.join(" / "),
    isSpecialResidual(e.residual) ? e.residual : "",
    e.mechanisms[0] ?? "",
  ].filter(Boolean)

  return (
    <a
      href={"#/" + m.id}
      data-home-model={m.id}
      onClick={(ev) => {
        ev.preventDefault()
        c.overview(m)
      }}
      class="group flex min-w-0 flex-col gap-3 rounded-md border border-line bg-paper px-4 py-3.5 transition-[border-color,background-color] duration-150 ease-out hover:border-line-strong hover:bg-surface-subtle/50"
    >
      <div class="flex items-baseline justify-between gap-2">
        <span class="truncate text-ui font-semibold text-ink group-hover:text-primary">{e.label}</span>
        <span class="shrink-0 font-mono text-caption text-soft tabular-nums">
          {weights.total ? weightLabel(weights.total) : contextLabel(m.context)}
        </span>
      </div>

      <LayerHairline e={e} />

      <div class="flex items-center justify-between gap-3 text-caption text-soft">
        <span class="shrink-0 font-mono tabular-nums">
          {m.layers.length} 层 · d {m.dim} · {contextLabel(m.context)}
        </span>
        <span class="truncate text-right text-body">{highlights.join(" · ")}</span>
      </div>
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
  const flagship = byId.get("dsv41")?.m ?? sorted[0].m

  return (
    <main class="homePage bg-canvas pb-16">
      {/* Direct Gallery Masthead — opens straight into architecture workspace & index, zero SaaS hero */}
      <section class="border-b border-line bg-paper">
        <div class={cn(wrap, "py-7 max-sm:py-5")}>
          <div class="flex flex-wrap items-end justify-between gap-5">
            <div class="max-w-2xl min-w-0">
              <h1 class="text-[32px] leading-[1.12] font-semibold tracking-[-0.03em] text-ink max-sm:text-[26px]">
                透视大模型内部架构
              </h1>
              <p class="mt-2 text-ui leading-relaxed text-body">
                覆盖 {entries.length} 个文本主干与 {totalLayers.toLocaleString("en-US")}{" "}
                个解码层，从层间全景直达单层算子、跨层共享与注意力原理推演。
              </p>
            </div>
            <div class="flex shrink-0 flex-wrap items-center gap-4">
              <button
                type="button"
                class={cn(primaryButton, "h-9 px-4 text-caption")}
                onClick={() => c.overview(flagship)}
              >
                进入模型全景
                <Icon name="arrow" />
              </button>
              <a
                href="#/compare"
                onClick={(ev) => {
                  ev.preventDefault()
                  c.compare({ items: [], mode: "matrix", diff: false, step: "attn" })
                }}
                class="text-caption font-medium text-primary underline-offset-4 hover:underline"
              >
                架构对比矩阵 →
              </a>
            </div>
          </div>

          {/* Problem-led curated shortcuts — hairline-divided, zero nested cards */}
          <div class="mt-6 grid grid-cols-1 gap-4 border-t border-line-subtle pt-4 md:grid-cols-3 md:gap-0 md:divide-x md:divide-line-subtle">
            <For each={comparisons.filter((v) => v.ids.every((id) => byId.has(id)))}>
              {(preset, i) => (
                <button
                  type="button"
                  onClick={() =>
                    c.compare({
                      items: preset.ids.map((id, idx) => ({ id, layer: preset.layers?.[idx] ?? 0 })),
                      mode: preset.mode,
                      diff: preset.diff,
                      step: preset.step,
                    })
                  }
                  class={cn(
                    "group flex min-w-0 items-baseline justify-between gap-3 text-left transition-colors",
                    i() === 0 ? "md:pr-5" : i() === 1 ? "md:px-5" : "md:pl-5",
                  )}
                >
                  <div class="min-w-0">
                    <div class="truncate text-ui font-medium text-ink group-hover:text-primary">
                      {preset.title}
                    </div>
                    <div class="mt-0.5 truncate text-caption text-soft">{preset.note}</div>
                  </div>
                  <span class="shrink-0 text-soft transition-transform duration-150 ease-out group-hover:translate-x-0.5 group-hover:text-primary">
                    →
                  </span>
                </button>
              )}
            </For>
          </div>
        </div>
      </section>

      <div class={cn(wrap, "mt-6")}>
        <section aria-label="模型索引">
          <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line pb-3">
            <div
              class="flex max-w-full min-w-0 items-center gap-1 overflow-x-auto"
              role="group"
              aria-label="按模型系列筛选"
            >
              {["", ...groups].map((f) => (
                <button
                  type="button"
                  aria-pressed={pressed(family() === f)}
                  onClick={() => setFamily(f)}
                  class="shrink-0 rounded-md px-2.5 py-1.5 text-caption font-medium whitespace-nowrap text-soft hover:bg-surface-hover hover:text-ink aria-pressed:bg-primary-soft aria-pressed:font-semibold aria-pressed:text-primary"
                >
                  {f || "全部"}
                </button>
              ))}
            </div>

            <div class="flex min-w-0 flex-1 items-center justify-end gap-3 sm:max-w-md">
              <form
                class="relative min-w-0 flex-1"
                onSubmit={(ev) => {
                  ev.preventDefault()
                  const first = filtered()[0]
                  if (first) c.overview(first.m)
                }}
              >
                <span class="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-soft">
                  <Icon name="search" />
                </span>
                <input
                  type="search"
                  value={query()}
                  aria-label="搜索全部模型或机制"
                  placeholder="搜索模型或机制，如 GLM-5.4、AttnRes、IndexPool…"
                  class={cn(inputStyle, "h-9 w-full pr-10 pl-9 text-caption")}
                  onInput={(ev) => setQuery(ev.currentTarget.value)}
                />
                <span class="pointer-events-none absolute top-1/2 right-2.5 -translate-y-1/2 font-mono text-caption text-faint tabular-nums">
                  {filtered().length}
                </span>
              </form>
              <Show when={query() || family()}>
                <button
                  type="button"
                  class="shrink-0 text-caption font-medium text-primary hover:underline"
                  onClick={() => {
                    setQuery("")
                    setFamily("")
                  }}
                >
                  重置筛选
                </button>
              </Show>
            </div>
          </div>

          <Show
            when={filtered().length > 0}
            fallback={
              <div class="py-14 text-center text-ui text-soft">
                未找到匹配的模型。
                <button
                  type="button"
                  class={cn(button, "ml-3")}
                  onClick={() => {
                    setQuery("")
                    setFamily("")
                  }}
                >
                  重置筛选
                </button>
              </div>
            }
          >
            <div class="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <For each={filtered()}>{(e) => <ModelCard e={e} c={c} />}</For>
            </div>
          </Show>
        </section>

        <footer class="mt-12 flex flex-wrap items-center justify-between gap-3 border-t border-line pt-5 text-caption text-soft">
          <div class="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span>LLMInside · 基于固定上游配置与源码校验编译</span>
            <a href="#/glm54?focus=27" class="hover:text-primary hover:underline">
              GLM-5.4 循环层 ↗
            </a>
            <a href="#/kimi-k31-pro?focus=27" class="hover:text-primary hover:underline">
              Kimi-K3.1 AttnRes ↗
            </a>
            <a href="#/dsv41/layer/14/read?op=root" class="hover:text-primary hover:underline">
              L14 mHC 算子图 ↗
            </a>
          </div>
          <span class="font-mono tabular-nums">
            {entries.length} Models · {totalLayers.toLocaleString("en-US")} Layers
          </span>
        </footer>
      </div>
    </main>
  )
}
