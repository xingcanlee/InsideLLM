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
  layers?: (model: Model, back: () => void) => JSX.Element
}) {
  const binding = !!p.layers
  const id = createUniqueId()
  const [query, setQuery] = createSignal("")
  const [family, setFamily] = createSignal("")
  const selectedIndex = () =>
    Math.max(
      0,
      sorted.findIndex((e) => e.m === p.selected),
    )
  const [cursor, setCursor] = createSignal(selectedIndex())
  const [navigating, setNavigating] = createSignal(false)
  // Browsing search results never changes the model whose layers are shown.
  const [candidate, setCandidate] = createSignal<Model | undefined>(binding ? p.selected : undefined)
  const results = createMemo(() => filterModels(query(), family()))
  const current = () => results()[cursor()]
  let popup!: HTMLElement, input!: HTMLInputElement, list!: HTMLDivElement
  function reset(text: string, group: string) {
    setQuery(text)
    setFamily(group)
    setCursor(0)
    setNavigating(true)
    list.scrollTop = 0
  }
  function reveal() {
    if (!list?.isConnected) return
    list.querySelector('[data-choice="' + current()?.m.id + '"]')?.scrollIntoView({ block: "nearest" })
  }
  function focusSearch() {
    // On touch screens let the user browse without raising the software keyboard.
    const target = binding && window.matchMedia("(pointer: coarse)").matches ? popup : input
    target.focus({ preventScroll: true })
    // In short landscape viewports the whole popover scrolls. Keep search in view.
    if (binding) popup.scrollTop = 0
    if (!binding || list.scrollHeight > list.clientHeight) requestAnimationFrame(reveal)
  }
  function browse() {
    setCandidate(undefined)
    requestAnimationFrame(() => {
      if (!input?.isConnected) return
      focusSearch()
    })
  }
  function select(m: Model, index: number) {
    setCursor(index)
    setNavigating(true)
    if (binding) setCandidate(m)
    else p.onSelect?.(m)
  }
  return (
    <Popover.Portal>
      <Popover.Content
        ref={popup}
        aria-label={binding ? "绑定真实模型与层" : "选择模型"}
        class={cn(
          "choicePopup modelPopup z-50 flex max-h-[min(640px,80dvh,var(--kb-popper-content-available-height,80dvh))] w-[min(430px,100vw-20px)] flex-col overflow-y-auto overscroll-contain rounded-xl border border-line bg-paper text-ui text-ink shadow-xl outline-none",
          binding &&
            "max-h-[min(560px,84dvh,var(--kb-popper-content-available-height,84dvh))] w-[min(440px,100vw-20px)] overflow-hidden [@media(max-height:400px)]:overflow-y-auto [@media(max-height:400px)]:[&>*]:shrink-0",
        )}
        onOpenAutoFocus={(e) => {
          e.preventDefault()
          if (candidate()) return
          reset("", "")
          setNavigating(false)
          setCursor(selectedIndex())
          focusSearch()
        }}
      >
        <Show keyed when={candidate()}>
          {(model) => p.layers!(model, browse)}
        </Show>
        <Show when={!candidate()}>
          <Show when={binding && p.selected}>
            <button
              type="button"
              class="inline-flex min-h-10 shrink-0 items-center gap-1 px-3 text-caption font-medium text-primary hover:bg-surface-subtle focus-visible:-outline-offset-2 pointer-coarse:min-h-11"
              onClick={() => setCandidate(p.selected)}
            >
              <Icon name="back" />
              返回当前层
            </button>
          </Show>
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
                class={cn(
                  "h-9 min-w-0 flex-1 bg-transparent text-ui text-ink outline-none placeholder:text-soft focus-visible:outline-none",
                  binding && "pointer-coarse:h-11 pointer-coarse:text-base",
                )}
                placeholder="搜索模型或机制"
                value={query()}
                onInput={(e) => reset(e.currentTarget.value, family())}
                onKeyDown={(e) => {
                  if (e.isComposing || !current()) return
                  if (e.key === "Enter") {
                    e.preventDefault()
                    select(current()!.m, cursor())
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
                focusSearch()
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
              binding && "min-h-0",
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
                    aria-selected={pressed(p.selected === e.m)}
                    data-active={navigating() && i() === cursor() ? "yes" : undefined}
                    class="choiceItem grid min-h-12 cursor-pointer grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 rounded-lg px-2.5 py-2 font-medium text-ink hover:bg-surface-hover aria-selected:bg-primary-soft aria-selected:text-primary data-[active=yes]:bg-surface-hover data-[active=yes]:inset-ring-1 data-[active=yes]:inset-ring-primary-border"
                    onClick={() => select(e.m, i())}
                  >
                    <span class="wrap-anywhere">{e.label}</span>
                    <span class="text-right text-caption font-normal text-soft tabular-nums">
                      {e.m.layers.length} 层
                    </span>
                    <span class="col-span-2 flex flex-wrap justify-between gap-x-2 text-caption font-normal text-soft">
                      <Show when={!binding}>
                        <span>
                          {[contextLabel(e.m.context), e.quant, e.feed].filter(Boolean).join(" · ")}
                        </span>
                      </Show>
                      <span>{e.kind}</span>
                    </span>
                  </div>
                </>
              )}
            </For>
          </div>
        </Show>
      </Popover.Content>
    </Popover.Portal>
  )
}
