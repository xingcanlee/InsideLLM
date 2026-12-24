import { createMemo, createSignal, For, Show } from "solid-js"
import type { Controller } from "../controller"
import { contextLabel, entries, groups, sorted, type Entry } from "../domain/catalog"
import { pressed } from "../domain/model"
import { parameters, weightLabel } from "../domain/parameters"
import { Icon } from "../visuals"
import { button, cn, inputStyle, primaryButton, wrap } from "./styles"
import { attentionColor, isSpecialResidual } from "./tokens"

const byId = new Map(sorted.map((e) => [e.m.id, e]))
const totalLayers = entries.reduce((sum, e) => sum + e.m.layers.length, 0)

const shortcuts = [
  { label: "GLM-5.4 循环层", href: "#/glm54?focus=27" },
  { label: "Kimi-K3.1 AttnRes", href: "#/kimi-k31-pro?focus=27" },
  { label: "L14 mHC 算子图", href: "#/dsv41/layer/14/read?op=root" },
]

const comparisons = [
  {
    title: "GLM 5.1 → 5.4 演进",
    note: "IndexShare · 量化 · Loop",
    ids: ["glm51", "glm52", "glm53", "glm54"],
    mode: "specs" as const,
    diff: true,
    step: "attn" as const,
  },
  {
    title: "四大 1M 长上下文路线",
    note: "CSA2 · KDA/DSA · Loop · IndexPool",
    ids: ["dsv41", "kimi-k31-pro", "glm54", "hy41-flash"],
    mode: "specs" as const,
    diff: false,
    step: "attn" as const,
  },
  {
    title: "Kimi vs 混元 LatentMoE",
    note: "单层算子与潜空间路由对比",
    ids: ["kimi-k31-pro", "hy41-flash"],
    mode: "layers" as const,
    diff: false,
    step: "ffn" as const,
    layers: [1, 1],
  },
]

function LayerHairline(p: { e: Entry }) {
  return (
    <div
      class="flex h-[3px] w-full gap-[0.5px] overflow-hidden rounded-full bg-surface-muted opacity-85"
      aria-hidden="true"
    >
      {p.e.m.layers.map((l) => (
        <span class="flex-1" style={{ background: attentionColor(l.attention) }} />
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
      class="group flex min-w-0 flex-col gap-3 rounded-xl border border-line/85 bg-paper px-4 py-3.5 shadow-[0_1px_2px_rgb(15_23_42/0.03)] transition-[border-color,box-shadow] hover:border-primary-border hover:shadow-sm"
    >
      <div class="flex items-baseline justify-between gap-2">
        <span class="truncate text-prose font-semibold text-ink group-hover:text-primary">{e.label}</span>
        <span class="shrink-0 font-mono text-caption text-soft tabular-nums">
          {weights.total ? weightLabel(weights.total) : contextLabel(m.context)}
        </span>
      </div>

      <LayerHairline e={e} />

      <div class="flex items-center justify-between gap-3 text-caption text-soft">
        <span class="shrink-0 font-mono tabular-nums">
          {m.layers.length} 层 · d {m.dim} · {contextLabel(m.context)}
        </span>
        <span class="truncate text-right text-body/85">{highlights.join(" · ")}</span>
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
    <main class="homePage pb-16">
      <section class="relative overflow-hidden border-b border-line-subtle bg-paper">
        <div
          class="pointer-events-none absolute inset-0 opacity-50"
          style={{
            background: "radial-gradient(50% 90% at 50% 0%, var(--color-primary-soft) 0%, transparent 72%)",
          }}
          aria-hidden="true"
        />
        <div class={cn(wrap, "relative py-14 text-center max-sm:py-9")}>
          <p class="font-mono text-caption text-soft">
            {entries.length} 个文本主干 · {totalLayers.toLocaleString("en-US")} 解码层 · 固定配置校验
          </p>
          <h1 class="mx-auto mt-3 max-w-2xl text-3xl leading-[1.2] font-semibold tracking-[-0.025em] text-ink sm:text-[40px]">
            透视大模型内部架构
          </h1>
          <p class="mx-auto mt-3 max-w-xl text-subhead leading-relaxed text-soft max-sm:text-prose">
            从层间全景到局部算子图，直观查阅注意力、残差流、专家路由与跨版本差异。
          </p>

          <form
            class="mx-auto mt-7 max-w-lg"
            onSubmit={(ev) => {
              ev.preventDefault()
              const first = filtered()[0]
              if (first) c.overview(first.m)
            }}
          >
            <div class="relative">
              <span class="pointer-events-none absolute top-1/2 left-3.5 -translate-y-1/2 text-soft">
                <Icon name="search" />
              </span>
              <input
                type="search"
                value={query()}
                aria-label="搜索全部模型或机制"
                placeholder="搜索模型或机制，如 GLM-5.4、AttnRes、IndexPool、LatentMoE…"
                class={cn(inputStyle, "h-11 w-full rounded-xl bg-paper pr-16 pl-10 text-ui shadow-xs")}
                onInput={(ev) => setQuery(ev.currentTarget.value)}
              />
              <span class="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2 font-mono text-caption text-faint tabular-nums">
                {filtered().length}
              </span>
            </div>
          </form>

          <div class="mt-5 flex flex-wrap items-center justify-center gap-2.5">
            <button
              type="button"
              class={cn(primaryButton, "h-9 rounded-xl px-4 text-ui")}
              onClick={() => c.overview(flagship)}
            >
              进入模型全景
              <Icon name="arrow" />
            </button>
            <button
              type="button"
              class={cn(button, "h-9 rounded-xl px-4 text-ui")}
              onClick={() => c.compare({ items: [], mode: "matrix", diff: false, step: "attn" })}
            >
              架构对比矩阵
            </button>
          </div>

          <div class="mt-5 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-caption text-soft">
            <For each={shortcuts}>
              {(item) => (
                <a
                  href={item.href}
                  class="underline-offset-4 transition-colors hover:text-primary hover:underline"
                >
                  {item.label} ↗
                </a>
              )}
            </For>
          </div>
        </div>
      </section>

      <div class={cn(wrap, "mt-8")}>
        <section aria-label="模型索引">
          <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line pb-3">
            <div class="flex max-w-full min-w-0 items-center gap-1 overflow-x-auto">
              {["", ...groups].map((f) => (
                <button
                  type="button"
                  aria-pressed={pressed(family() === f)}
                  onClick={() => setFamily(f)}
                  class="shrink-0 rounded-lg px-2.5 py-1 text-ui font-medium whitespace-nowrap text-soft hover:bg-surface-hover hover:text-ink aria-pressed:bg-primary-soft aria-pressed:font-semibold aria-pressed:text-primary"
                >
                  {f || "全部"}
                </button>
              ))}
            </div>
            <div class="flex items-center gap-3 text-caption text-soft">
              <Show when={query() || family()}>
                <button
                  type="button"
                  class="font-medium text-primary hover:underline"
                  onClick={() => {
                    setQuery("")
                    setFamily("")
                  }}
                >
                  重置筛选
                </button>
              </Show>
              <span class="font-mono tabular-nums">{filtered().length} 个模型</span>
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

        <section aria-label="精选对比" class="mt-12 border-t border-line pt-7">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h2 class="text-ui font-semibold text-ink">精选对比</h2>
            <a href="#/compare" class="text-caption font-medium text-primary hover:underline">
              全部对比矩阵 →
            </a>
          </div>
          <div class="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
            <For each={comparisons.filter((v) => v.ids.every((id) => byId.has(id)))}>
              {(preset) => (
                <button
                  type="button"
                  onClick={() =>
                    c.compare({
                      items: preset.ids.map((id, i) => ({ id, layer: preset.layers?.[i] ?? 0 })),
                      mode: preset.mode,
                      diff: preset.diff,
                      step: preset.step,
                    })
                  }
                  class="group flex items-center justify-between gap-3 rounded-xl border border-line/85 bg-paper px-4 py-3 text-left transition-[border-color,box-shadow] hover:border-primary-border hover:shadow-sm"
                >
                  <div class="min-w-0">
                    <div class="truncate text-ui font-medium text-ink group-hover:text-primary">
                      {preset.title}
                    </div>
                    <div class="mt-0.5 truncate text-caption text-soft">{preset.note}</div>
                  </div>
                  <span class="shrink-0 text-soft transition-transform group-hover:translate-x-0.5 group-hover:text-primary">
                    →
                  </span>
                </button>
              )}
            </For>
          </div>
        </section>

        <footer class="mt-10 flex flex-wrap items-center justify-between gap-2 border-t border-line-subtle pt-5 text-caption text-faint">
          <span>LLMInside · 基于固定上游配置与源码校验编译</span>
          <span class="font-mono tabular-nums">
            {entries.length} Models · {totalLayers.toLocaleString("en-US")} Layers
          </span>
        </footer>
      </div>
    </main>
  )
}
