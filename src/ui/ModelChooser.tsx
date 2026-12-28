import { Popover } from "@kobalte/core/popover"
import type { JSX } from "@solidjs/web"
import { createMemo, createSignal, createUniqueId, For, Show } from "solid-js"
import { contextLabel, filterModels, sorted } from "../domain/catalog"
import { pressed, type Model } from "../domain/model"
import { Icon } from "../visuals"
import { FamilyFilter } from "./FamilyFilter"
import { cn } from "./styles"

export function ModelChooser(p: {
  selected?: Model
  onSelect?: (model: Model) => void
  header?: JSX.Element
  layers?: (model: Model) => JSX.Element
}) {
  const binding = !!p.layers
  const id = createUniqueId()
  const [query, setQuery] = createSignal("")
  const [family, setFamily] = createSignal("")
  const [cursor, setCursor] = createSignal(0)
  const [navigating, setNavigating] = createSignal(false)
  const results = createMemo(() => filterModels(query(), family()))
  const current = () => results()[cursor()]
  let input!: HTMLInputElement, list!: HTMLDivElement
  function reset(text: string, group: string) {
    setQuery(text)
    setFamily(group)
    setCursor(0)
    setNavigating(true)
    list.scrollTop = 0
  }
  function reveal() {
    list.querySelector('[data-choice="' + current()?.m.id + '"]')?.scrollIntoView({ block: "nearest" })
  }
  function select(m: Model, index: number) {
    setCursor(index)
    setNavigating(true)
    p.onSelect?.(m)
  }
  return (
    <Popover.Portal>
      <Popover.Content
        aria-label={binding ? "绑定真实模型与层" : "选择模型"}
        class={cn(
          "choicePopup modelPopup z-50 flex max-h-[min(640px,80dvh,var(--kb-popper-content-available-height,80dvh))] w-[min(430px,100vw-20px)] flex-col overflow-y-auto overscroll-contain rounded-xl border border-line bg-paper text-ui text-ink shadow-xl outline-none",
          binding &&
            "max-h-[min(680px,84dvh,var(--kb-popper-content-available-height,84dvh))] w-[min(480px,100vw-20px)]",
        )}
        onOpenAutoFocus={(e) => {
          e.preventDefault()
          reset("", "")
          setNavigating(false)
          setCursor(
            Math.max(
              0,
              sorted.findIndex((e) => e.m === p.selected),
            ),
          )
          input.focus({ preventScroll: true })
          requestAnimationFrame(reveal)
        }}
      >
        {p.header}
        <div class="shrink-0 border-b border-line-subtle bg-paper px-3 py-2.5">
          <label class="flex items-center gap-2 rounded-lg border border-line bg-surface-subtle px-2.5 text-soft focus-within:border-primary focus-within:bg-paper focus-within:ring-3 focus-within:ring-primary/15">
            <Icon name="search" />
            <input
              ref={input}
              role="combobox"
              aria-label={binding ? "搜索模型或注意力机制" : "搜索模型或机制"}
              aria-controls={id}
              aria-expanded="true"
              aria-autocomplete="list"
              aria-activedescendant={current() ? id + "-" + current()!.m.id : undefined}
              class="h-9 min-w-0 flex-1 bg-transparent text-ui text-ink outline-none placeholder:text-soft focus-visible:outline-none"
              placeholder="搜索模型或机制"
              value={query()}
              onInput={(e) => reset(e.currentTarget.value, family())}
              onKeyDown={(e) => {
                if (e.isComposing || !current()) return
                if (e.key === "Enter") {
                  e.preventDefault()
                  select(current()!.m, cursor())
                  if (binding) list.nextElementSibling?.querySelector("button")?.focus()
                }
                if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                  e.preventDefault()
                  setNavigating(true)
                  setCursor(
                    (i) => (i + results().length + (e.key === "ArrowDown" ? 1 : -1)) % results().length,
                  )
                  requestAnimationFrame(reveal)
                }
              }}
            />
            <span class="shrink-0 text-caption tabular-nums" aria-live="polite">
              {results().length} 个
            </span>
          </label>
          <FamilyFilter
            variant="picker"
            value={family()}
            onSelect={(f) => {
              reset(query(), f)
              input.focus({ preventScroll: true })
            }}
          />
        </div>
        <div
          id={id}
          ref={list}
          role="listbox"
          aria-label={binding ? "选择参照模型" : "模型"}
          class={cn(
            "scroll-surface min-h-28 scroll-stable overflow-y-auto overscroll-contain p-1.5",
            binding && "max-h-[220px] border-b border-line",
          )}
        >
          <For each={results()} fallback={<p class="py-8 text-center text-ui text-soft">未找到匹配模型</p>}>
            {(e, i) => (
              <>
                <Show when={!family() && results()[i() - 1]?.family !== e.family}>
                  <div role="presentation" class="px-2.5 pt-2.5 pb-1 text-caption font-semibold text-soft">
                    {e.family}
                  </div>
                </Show>
                <div
                  role="option"
                  id={id + "-" + e.m.id}
                  data-choice={e.m.id}
                  aria-selected={pressed(binding ? i() === cursor() : p.selected === e.m)}
                  data-active={navigating() && i() === cursor() ? "yes" : undefined}
                  class="choiceItem grid min-h-12 cursor-pointer grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 rounded-lg px-2.5 py-2 font-medium text-ink hover:bg-surface-hover aria-selected:bg-primary-soft aria-selected:text-primary data-[active=yes]:bg-surface-hover data-[active=yes]:inset-ring-1 data-[active=yes]:inset-ring-primary-border"
                  onClick={() => select(e.m, i())}
                >
                  <span class="wrap-anywhere">{e.label}</span>
                  <span class="text-right text-caption font-normal text-soft tabular-nums">
                    {e.m.layers.length} 层
                  </span>
                  <span class="col-span-2 flex flex-wrap justify-between gap-x-2 text-caption font-normal text-soft">
                    <span>{[contextLabel(e.m.context), e.quant, e.feed].filter(Boolean).join(" · ")}</span>
                    <span>{e.kind}</span>
                  </span>
                </div>
              </>
            )}
          </For>
        </div>
        <Show keyed when={p.layers && current()?.m}>
          {(m) => <div class="min-h-24 overflow-y-auto">{p.layers!(m)}</div>}
        </Show>
      </Popover.Content>
    </Popover.Portal>
  )
}
