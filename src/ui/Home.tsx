import { Popover } from "@kobalte/core/popover"
import { createMemo, createSignal, For, onCleanup, Show } from "solid-js"
import type { Controller } from "../controller"
import { contextLabel, entryById, filterModels, groups, type Entry } from "../domain/catalog"
import { Icon } from "../visuals"
import { createCatalogFilters } from "./catalogFilters"
import { FamilyFilter } from "./FamilyFilter"
import { formatWeight, HomePreview, LayerBarcode, paramsById } from "./HomePreview"
import { cn, inputStyle, primaryButton, subtleButton, wrap } from "./styles"

const actionSize = "h-9 w-[6.5rem] shrink-0 px-2"

const comparisons = [
  {
    title: "GLM 5.1 → 5.4 版本演进",
    note: "索引复用、量化变更与两轮循环权重共享",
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
    title: "Kimi 与混元的 LatentMoE 专家",
    note: "单层 LatentMoE 投影与路由算子对照",
    ids: ["kimi-k31-pro", "hy41-flash"],
    mode: "layers" as const,
    diff: false,
    step: "ffn" as const,
    layers: [1, 1],
  },
]

const rowColumns =
  "grid items-center gap-x-6 px-3 lg:grid-cols-[minmax(210px,1.15fr)_minmax(190px,1.35fr)_9ch]"

function Topics(p: { c: Controller }) {
  return (
    <Popover placement="bottom-end" gutter={6}>
      <Popover.Trigger class={cn(subtleButton, actionSize)}>
        探索专题 <Icon name="chevronDown" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          aria-label="探索专题"
          class="choicePopup z-50 grid max-h-[75dvh] w-[min(340px,92vw)] overflow-y-auto rounded-lg border border-line bg-paper p-2 text-ui shadow-lg focus:outline-none"
        >
          <For each={comparisons.filter((v) => v.ids.every((id) => entryById.has(id)))}>
            {(preset) => (
              <button
                type="button"
                class="rounded-md px-3 py-2 text-left font-medium hover:bg-surface-hover focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-primary"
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
          <div class="mt-2 grid border-t border-line pt-2 text-caption text-primary [&>a]:rounded-md [&>a]:px-3 [&>a]:py-2 [&>a:focus-visible]:outline-2 [&>a:focus-visible]:-outline-offset-2 [&>a:focus-visible]:outline-primary [&>a:hover]:bg-surface-hover">
            <a href="#/glm54?focus=27">GLM-5.4 循环层</a>
            <a href="#/kimi-k31-pro?focus=27">Kimi-K3.1 AttnRes</a>
            <a href="#/dsv41/layer/14/read?op=root">DeepSeek-V4.1 L14 mHC 算子图</a>
          </div>
        </Popover.Content>
      </Popover.Portal>
    </Popover>
  )
}

function ModelRow(p: { e: Entry; active: boolean; c: Controller; onPreview: (id: string) => void }) {
  const m = () => p.e.m
  const w = () => paramsById.get(m().id)!
  return (
    <a
      href={"#/" + m().id}
      data-home-model={m().id}
      data-selected={p.active ? "true" : undefined}
      onFocus={() => p.onPreview(m().id)}
      onClick={(ev) => {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return
        ev.preventDefault()
        p.c.overview(m())
      }}
      class={cn(
        rowColumns,
        "group min-h-12 gap-y-1.5 border-b border-line-subtle py-2.5 text-right text-caption text-body transition-colors hover:bg-surface-subtle focus-visible:bg-primary-soft focus-visible:outline-offset-[-2px] max-lg:grid-cols-[minmax(0,1fr)_auto] max-lg:gap-x-3 max-sm:px-1.5 xl:border-l-2",
        p.active ? "xl:border-l-primary xl:bg-surface-selected/60" : "xl:border-l-transparent",
      )}
    >
      <span class="truncate text-left text-ui font-medium tracking-[-0.01em] text-ink group-hover:text-primary">
        {p.e.label}
      </span>

      <span class="min-w-0 max-lg:order-3 max-lg:col-span-2 max-lg:flex max-lg:items-center max-lg:gap-3">
        <LayerBarcode e={p.e} />
        <span class="shrink-0 font-mono text-caption text-soft lg:hidden">
          {m().layers.length} 层 · {contextLabel(m().context)}
        </span>
      </span>

      <span class="font-mono whitespace-nowrap text-body max-lg:order-2">{formatWeight(w().total)}</span>
    </a>
  )
}

export function Home(p: { c: Controller }) {
  const c = p.c
  const { filters, update, reset } = createCatalogFilters("home")
  const [previewId, setPreviewId] = createSignal<string | null>(null)

  const filtered = createMemo(() => filterModels(filters().query, filters().family))

  const groupedSections = createMemo(() => {
    if (filters().family) return null
    const list = filtered()
    return groups
      .map((family) => ({ family, items: list.filter((e) => e.family === family) }))
      .filter((g) => g.items.length > 0)
  })

  const activeEntry = createMemo(() => {
    const list = filtered()
    if (!list.length) return undefined
    const id = previewId()
    return (id ? list.find((e) => e.m.id === id) : undefined) ?? list[0]
  })

  // Wait for the pointer to settle so crossing rows en route to the preview
  // cannot redirect its actions. Keyboard focus still selects immediately.
  let pending: ReturnType<typeof setTimeout> | undefined
  function cancelPreview() {
    clearTimeout(pending)
  }
  function previewWhenStill(event: PointerEvent) {
    cancelPreview()
    if (event.pointerType === "touch" || !(event.target instanceof Element)) return
    const id = event.target.closest<HTMLElement>("[data-home-model]")?.dataset.homeModel
    if (id && id !== activeEntry()?.m.id) pending = setTimeout(() => setPreviewId(id), 150)
  }
  onCleanup(cancelPreview)

  function handleListKeyDown(ev: KeyboardEvent) {
    if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return
    const current = (ev.target as HTMLElement | null)?.closest<HTMLAnchorElement>("[data-home-model]")
    if (!current) return
    const container = ev.currentTarget as HTMLElement
    const rows = Array.from(container.querySelectorAll<HTMLAnchorElement>("[data-home-model]"))
    const idx = rows.indexOf(current)
    if (idx === -1) return
    const nextIdx = ev.key === "ArrowDown" ? idx + 1 : idx - 1
    if (nextIdx >= 0 && nextIdx < rows.length) {
      ev.preventDefault()
      rows[nextIdx].focus()
    }
  }

  return (
    <main class={cn(wrap, "homePage pt-8 pb-16 max-sm:pt-5")}>
      <div class="flex flex-wrap items-center gap-x-2 gap-y-3">
        <div class="flex items-baseline gap-3">
          <h1 class="text-[32px] leading-[1.12] font-semibold tracking-[-0.032em] text-ink max-sm:text-[26px]">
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
            const target = activeEntry() ?? filtered()[0]
            if (target) c.overview(target.m)
          }}
        >
          <label class="relative min-w-0 flex-1">
            <span class="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-soft">
              <Icon name="search" />
            </span>
            <input
              type="search"
              value={filters().query}
              aria-label="搜索全部模型或机制"
              placeholder="搜索模型或机制"
              class={cn(inputStyle, "h-9 w-full pl-9")}
              onInput={(ev) => update({ query: ev.currentTarget.value })}
            />
          </label>
          <button
            type="submit"
            class={cn(
              primaryButton,
              actionSize,
              "xl:border-line xl:bg-paper xl:text-primary xl:hover:border-line-strong xl:hover:bg-surface-hover",
            )}
            disabled={!filtered().length}
            title={activeEntry() ? `进入 ${activeEntry()!.label}` : undefined}
          >
            进入模型全景
          </button>
        </form>
        <div class="ml-auto flex sm:ml-0">
          <Topics c={c} />
        </div>
      </div>

      <div class="mt-5 flex flex-wrap items-center gap-x-5 border-b border-line max-sm:mt-3">
        <FamilyFilter variant="index" value={filters().family} onSelect={(family) => update({ family })} />
        <Show when={filters().query || filters().family}>
          <button
            type="button"
            class="py-2 text-caption font-medium text-primary hover:underline"
            onClick={() => {
              setPreviewId(null)
              reset()
            }}
          >
            重置筛选
          </button>
        </Show>
        <div class="ml-auto flex flex-wrap items-center gap-x-4 gap-y-1 py-2 text-caption text-soft max-sm:gap-x-3">
          <span class="inline-flex items-center gap-1.5">
            <span class="h-3 w-1.5 bg-mech-attn" aria-hidden="true" />
            全局 / 稀疏
          </span>
          <span class="inline-flex items-center gap-1.5">
            <span class="h-2 w-1.5 bg-mech-linear" aria-hidden="true" />
            线性 / 滑窗
          </span>
          <span class="inline-flex items-center gap-1.5">
            <span class="size-1.5 bg-mech-engram" aria-hidden="true" />
            Engram / PLE
          </span>
          <Show when={filtered().some((entry) => entry.m.draft.length)}>
            <span class="inline-flex items-center gap-1.5">
              <span class="h-2.5 w-1.5 bg-mech-draft" aria-hidden="true" />
              DSpark
            </span>
          </Show>
        </div>
      </div>

      <div class="mt-5 xl:grid xl:grid-cols-[minmax(0,1fr)_384px] xl:items-start xl:gap-10">
        <section
          aria-label="模型索引"
          class="min-w-0"
          onKeyDown={handleListKeyDown}
          onPointerMove={previewWhenStill}
          onPointerLeave={cancelPreview}
          onPointerCancel={cancelPreview}
          onFocusIn={cancelPreview}
        >
          <Show
            when={filtered().length}
            fallback={<p class="py-12 text-center text-ui text-soft">未找到匹配的模型</p>}
          >
            <div
              class={cn(
                rowColumns,
                "sticky top-0 z-10 border-b border-line-subtle bg-canvas py-2 text-right text-caption text-soft max-lg:hidden xl:border-l-2 xl:border-l-transparent",
              )}
            >
              <span class="text-left">模型</span>
              <span class="text-left">层序列</span>
              <span title="按文本主干主要矩阵估算">估算参数</span>
            </div>
            <Show
              when={groupedSections()}
              fallback={
                <For each={filtered()}>
                  {(e) => (
                    <ModelRow e={e} active={activeEntry()?.m.id === e.m.id} c={c} onPreview={setPreviewId} />
                  )}
                </For>
              }
            >
              {(sections) => (
                <For each={sections()}>
                  {(group, i) => (
                    <div>
                      <div
                        class={cn(
                          "px-3 pb-1.5 text-caption font-medium text-soft max-sm:px-1.5",
                          i() === 0 ? "pt-3" : "pt-6",
                        )}
                      >
                        {group.family}
                      </div>
                      <For each={group.items}>
                        {(e) => (
                          <ModelRow
                            e={e}
                            active={activeEntry()?.m.id === e.m.id}
                            c={c}
                            onPreview={setPreviewId}
                          />
                        )}
                      </For>
                    </div>
                  )}
                </For>
              )}
            </Show>
          </Show>
        </section>

        <Show when={activeEntry()}>
          <HomePreview e={activeEntry()!} c={c} />
        </Show>
      </div>
    </main>
  )
}
