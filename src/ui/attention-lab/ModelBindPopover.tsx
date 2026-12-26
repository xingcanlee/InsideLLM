import { Popover } from "@kobalte/core/popover"
import { For, Show, createMemo, createSignal } from "solid-js"
import { contextLabel, groups, sorted } from "../../domain/catalog"
import { label, nameOf, pressed, type Layer, type Model } from "../../domain/model"
import { Icon } from "../../visuals"
import { cn, segmented, segmentedItem, subtleButton } from "../styles"
import { attentionColor, attentionWash } from "../tokens"

export function ModelBindPopover(p: {
  bound: boolean
  model: Model
  layer: Layer
  onBind: (m: Model, layerIdx: number) => void
  onUnbind: () => void
}) {
  const [open, setOpen] = createSignal(false)
  const [query, setQuery] = createSignal("")
  const [family, setFamily] = createSignal("")
  const [previewId, setPreviewId] = createSignal(p.model.id)
  let input!: HTMLInputElement
  let list!: HTMLDivElement

  const results = createMemo(() => {
    const terms = query().toLowerCase().trim().split(/\s+/).filter(Boolean)
    return sorted.filter(
      (e) => (!family() || family() === e.family) && terms.every((t) => e.text.includes(t)),
    )
  })

  const previewModel = createMemo(() => sorted.find((e) => e.m.id === previewId())?.m ?? p.model)

  const distinctAttentionLayers = createMemo(() => {
    const m = previewModel()
    const seen = new Set<string>()
    const picks: Layer[] = []
    for (const l of m.layers) {
      const key = `${l.attention}:${l.ratio}:${l.kv === l.index ? "prod" : l.kv !== null ? "reuse" : "std"}`
      if (!seen.has(key)) {
        seen.add(key)
        picks.push(l)
      }
      if (picks.length >= 6) break
    }
    return picks
  })

  function handleOpenChange(next: boolean) {
    setOpen(next)
    if (next) {
      setQuery("")
      setFamily("")
      setPreviewId(p.model.id)
    }
  }

  function bindLayer(m: Model, layerIdx: number) {
    p.onBind(m, layerIdx)
    setOpen(false)
  }

  function unbind() {
    p.onUnbind()
    setOpen(false)
  }

  return (
    <Popover open={open()} onOpenChange={handleOpenChange} placement="bottom-end" gutter={6}>
      <Popover.Trigger
        aria-label="绑定模型与层"
        class={cn(
          "inline-flex h-7 max-w-[220px] shrink-0 items-center gap-1.5 rounded-lg px-2 text-caption font-medium transition-colors focus-visible:outline-2 focus-visible:outline-primary [&>svg]:shrink-0 [&>svg]:text-faint [&>svg]:transition-transform data-expanded:[&>svg]:rotate-180",
          p.bound
            ? "bg-primary-soft text-primary hover:bg-primary-soft/80"
            : "text-body hover:bg-surface-hover hover:text-ink",
        )}
      >
        <span class="flex min-w-0 items-center gap-1.5 truncate">
          <span
            class="size-1.5 shrink-0 rounded-full"
            style={{
              "background-color": p.bound ? attentionColor(p.layer.attention) : "var(--color-faint)",
            }}
            aria-hidden="true"
          />
          <span class="truncate">{p.bound ? `${nameOf(p.model)} · ${label(p.layer)}` : "绑定模型"}</span>
        </span>
        <Icon name="chevronDown" />
      </Popover.Trigger>

      <Popover.Portal>
        <Popover.Content
          aria-label="绑定真实模型与层"
          class="choicePopup modelPopup z-50 flex max-h-[min(680px,84dvh)] w-[min(480px,calc(100vw-20px))] flex-col overflow-hidden rounded-xl border border-line bg-paper text-ui text-ink shadow-xl outline-none"
          onOpenAutoFocus={(e) => {
            e.preventDefault()
            input.focus({ preventScroll: true })
            requestAnimationFrame(() => {
              list?.querySelector(`[data-choice="${previewId()}"]`)?.scrollIntoView({ block: "nearest" })
            })
          }}
        >
          <Show when={p.bound}>
            <div class="flex items-center justify-between gap-2 border-b border-line-subtle bg-primary-soft/50 px-3 py-2 text-caption">
              <span class="min-w-0 truncate text-body">
                已绑定 <b class="font-semibold text-ink">{nameOf(p.model)}</b> · {label(p.layer)}（
                {p.layer.attention}）
              </span>
              <button
                type="button"
                class={cn(subtleButton, "shrink-0 bg-paper px-2 py-1 text-primary hover:bg-surface-hover")}
                onClick={unbind}
              >
                切回自由探索
              </button>
            </div>
          </Show>

          <div class="border-b border-line-subtle bg-paper px-3 pt-2.5 pb-2.5">
            <label class="flex items-center gap-2 rounded-lg border border-line bg-surface-subtle px-2.5 text-soft focus-within:border-primary focus-within:bg-paper focus-within:ring-3 focus-within:ring-primary/15">
              <Icon name="search" />
              <input
                ref={input}
                type="search"
                aria-label="搜索模型或注意力机制"
                placeholder="搜索模型或机制（如 DeepSeek、MLA、GDN、KDA）"
                class="h-8 min-w-0 flex-1 bg-transparent text-ui text-ink outline-none placeholder:text-soft focus-visible:outline-none"
                value={query()}
                onInput={(e) => {
                  setQuery(e.currentTarget.value)
                  if (list) list.scrollTop = 0
                }}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    e.preventDefault()
                    e.stopPropagation()
                    setOpen(false)
                  }
                }}
              />
              <span class="shrink-0 text-caption tabular-nums">{results().length} 个</span>
            </label>

            <div class={cn(segmented, "mt-2 flex w-full gap-0.5")}>
              {["", ...groups].map((f) => (
                <button
                  type="button"
                  class={cn(segmentedItem, "flex-1 px-1 py-1 max-xs:text-[11px]")}
                  aria-pressed={pressed(family() === f)}
                  onClick={() => {
                    setFamily(f)
                    if (list) list.scrollTop = 0
                    input.focus({ preventScroll: true })
                  }}
                >
                  {f || "全部"}
                </button>
              ))}
            </div>
          </div>

          <div
            ref={list}
            role="listbox"
            aria-label="选择参照模型"
            class="scroll-surface max-h-[220px] min-h-28 scroll-stable overflow-y-auto overscroll-contain border-b border-line p-1.5"
          >
            <For
              each={results()}
              fallback={<p class="py-8 text-center text-caption text-soft">未找到匹配模型</p>}
            >
              {(e, i) => (
                <>
                  <Show when={!family() && results()[i() - 1]?.family !== e.family}>
                    <div class="px-2.5 pt-2 pb-1 text-caption font-semibold text-soft">{e.family}</div>
                  </Show>
                  <button
                    type="button"
                    role="option"
                    data-choice={e.m.id}
                    aria-selected={pressed(previewModel().id === e.m.id)}
                    class="grid w-full grid-cols-[minmax(0,1fr)_auto_48px] items-center gap-2 rounded-lg px-2.5 py-1.5 text-left font-medium text-ink hover:bg-surface-hover aria-selected:bg-primary-soft aria-selected:text-primary"
                    onClick={() => setPreviewId(e.m.id)}
                  >
                    <span class="min-w-0 truncate text-ui">
                      {e.label}
                      <span class="block truncate text-caption font-normal text-soft">
                        {contextLabel(e.m.context)} · {e.kind}
                      </span>
                    </span>
                    <span class="flex items-center gap-1">
                      <For each={e.kinds.slice(0, 3)}>
                        {(k) => (
                          <span
                            class="rounded px-1.5 py-0.5 font-mono text-[11px] font-medium"
                            style={{
                              color: attentionColor(k),
                              "background-color": attentionWash(k),
                            }}
                          >
                            {k}
                          </span>
                        )}
                      </For>
                    </span>
                    <span class="text-right text-caption font-normal text-soft tabular-nums">
                      {e.m.layers.length} 层
                    </span>
                  </button>
                </>
              )}
            </For>
          </div>

          <div class="bg-surface-subtle/60 px-3 py-2.5">
            <div class="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div class="text-caption font-semibold text-ink">
                {nameOf(previewModel())} · 点击任意层立即绑定
              </div>
              <div class="flex flex-wrap gap-1">
                <For each={distinctAttentionLayers()}>
                  {(l) => (
                    <button
                      type="button"
                      class="rounded-md border border-line bg-paper px-1.5 py-0.5 font-mono text-[11px] font-medium hover:border-line-strong"
                      style={{ color: attentionColor(l.attention) }}
                      onClick={() => bindLayer(previewModel(), l.index)}
                    >
                      L{l.index}·{l.attention}
                    </button>
                  )}
                </For>
              </div>
            </div>

            <div class="scroll-surface grid max-h-[164px] grid-cols-[repeat(auto-fill,minmax(50px,1fr))] gap-1 overflow-y-auto pr-0.5">
              <For each={previewModel().layers}>
                {(l) => {
                  const isCurrent = () =>
                    p.bound && previewModel().id === p.model.id && l.index === p.layer.index
                  const col = attentionColor(l.attention)
                  const wash = attentionWash(l.attention)
                  return (
                    <button
                      type="button"
                      title={`L${l.index} · ${l.attention}${l.ratio ? ` (${l.ratio}:1)` : ""}${l.kv !== null && l.kv !== l.index ? ` · 复用 L${l.kv} KV` : ""}`}
                      style={{
                        "background-color": isCurrent() ? col : wash,
                        "border-color": col,
                        color: isCurrent() ? "var(--color-primary-fg)" : col,
                      }}
                      class={cn(
                        "flex flex-col items-center justify-center rounded-md border px-1 py-1 font-mono text-[11px] leading-tight transition-transform hover:brightness-95",
                        isCurrent() ? "font-bold shadow-xs" : "border-opacity-40 font-medium",
                      )}
                      onClick={() => bindLayer(previewModel(), l.index)}
                    >
                      <span>L{l.index}</span>
                      <span class="text-[10px] opacity-85">{l.attention}</span>
                    </button>
                  )
                }}
              </For>
            </div>
          </div>
        </Popover.Content>
      </Popover.Portal>
    </Popover>
  )
}
