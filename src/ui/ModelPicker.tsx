import { sorted, groups, contextLabel } from "../domain/catalog"
import { Popover } from "@kobalte/core/popover"
import { createMemo, createSignal, For, Show } from "solid-js"
import { type Controller } from "../controller"
import { nameOf, pressed, type Model } from "../domain/model"
import { Icon } from "../visuals"
import { cn, segmented, segmentedItem, trigger } from "./styles"

export function ModelPicker(p: { c: Controller }) {
  const [open, setOpen] = createSignal(false)
  const [query, setQuery] = createSignal("")
  const [family, setFamily] = createSignal("")
  const [cursor, setCursor] = createSignal(0)
  const [navigating, setNavigating] = createSignal(false)
  let input!: HTMLInputElement, list!: HTMLDivElement
  const results = createMemo(() => {
    const terms = query().toLowerCase().trim().split(/\s+/)
    return sorted.filter(
      (e) => (!family() || family() === e.family) && terms.every((t) => e.text.includes(t)),
    )
  })
  const current = () => results()[cursor()]
  function reset(text: string, group: string) {
    setQuery(text)
    setFamily(group)
    setCursor(0)
    list.scrollTop = 0
  }
  function show(state: boolean) {
    setOpen(state)
    if (state) {
      setFamily("")
      setQuery("")
      setNavigating(false)
      setCursor(sorted.findIndex((e) => e.m.id === p.c.route.model))
    }
  }
  function reveal() {
    list?.querySelector('[data-choice="' + current()?.m.id + '"]')?.scrollIntoView({ block: "nearest" })
  }
  function select(m: Model) {
    setOpen(false)
    if (p.c.route.view === "home" || m.id !== p.c.route.model) p.c.overview(m)
  }
  return (
    <div class="modelMenu ml-5 min-w-0 max-sm:ml-0 max-sm:flex-1">
      <Popover open={open()} onOpenChange={show} placement="bottom-start" gutter={6}>
        <Popover.Trigger
          aria-label="选择模型"
          class={cn(trigger, "modelName max-sm:gap-1 max-sm:px-1.5 max-sm:text-caption sm:min-w-[245px]")}
        >
          <span class="truncate">
            {p.c.route.view === "home" ? `选择模型 · ${sorted.length}` : nameOf(p.c.model())}
          </span>
          <Icon name="next" />
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            aria-label="选择模型"
            class="choicePopup modelPopup z-50 flex max-h-[min(640px,80dvh)] w-[min(430px,100vw-20px)] flex-col rounded-xl border border-line bg-paper text-ui text-ink shadow-xl outline-none"
            onOpenAutoFocus={(e) => {
              e.preventDefault()
              input.focus({ preventScroll: true })
              requestAnimationFrame(reveal)
            }}
          >
            <div class="border-b border-line-subtle bg-paper px-3 pt-2.5 pb-2.5">
              <label class="flex items-center gap-2 rounded-lg border border-line bg-surface-subtle px-2.5 text-soft focus-within:border-primary focus-within:bg-paper focus-within:ring-3 focus-within:ring-primary/15">
                <Icon name="search" />
                <input
                  ref={input}
                  role="combobox"
                  aria-label="搜索模型或机制"
                  aria-controls="models"
                  aria-expanded="true"
                  aria-autocomplete="list"
                  aria-activedescendant={current() ? "option-" + current()!.m.id : undefined}
                  class="h-9 min-w-0 flex-1 bg-transparent text-ui text-ink outline-none placeholder:text-soft focus-visible:outline-none"
                  placeholder="搜索模型或机制"
                  value={query()}
                  onInput={(e) => {
                    reset(e.currentTarget.value, family())
                    setNavigating(e.currentTarget.value.trim().length > 0)
                  }}
                  onKeyDown={(e) => {
                    if (e.isComposing) return
                    if (e.key === "Escape") {
                      e.preventDefault()
                      e.stopPropagation()
                      setOpen(false)
                      return
                    }
                    if (!results().length) return
                    if (e.key === "Enter") {
                      e.preventDefault()
                      select(current()!.m)
                    }
                    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                      e.preventDefault()
                      setNavigating(true)
                      setCursor(
                        (i) => (i + results().length + (e.key === "ArrowDown" ? 1 : -1)) % results().length,
                      )
                      reveal()
                    }
                  }}
                />
                <span class="shrink-0 text-caption tabular-nums" aria-live="polite">
                  {results().length} 个
                </span>
              </label>
              <div class={cn(segmented, "mt-2 flex w-full gap-0.5")}>
                {["", ...groups].map((f) => (
                  <button
                    class={cn(segmentedItem, "flex-1 px-1 py-1 max-xs:text-[11px]")}
                    aria-pressed={pressed(family() === f)}
                    onClick={() => {
                      reset(query(), f)
                      setNavigating(false)
                      input.focus({ preventScroll: true })
                    }}
                  >
                    {f || "全部"}
                  </button>
                ))}
              </div>
            </div>
            <div
              id="models"
              ref={list}
              role="listbox"
              aria-label="模型"
              class="scroll-surface min-h-36 scroll-stable overflow-y-auto overscroll-contain p-1.5"
            >
              <For
                each={results()}
                fallback={<p class="pt-12 text-center text-ui text-soft">未找到匹配模型</p>}
              >
                {(e, i) => (
                  <>
                    <Show when={!family() && results()[i() - 1]?.family !== e.family}>
                      <div
                        role="presentation"
                        class="px-2.5 pt-2.5 pb-1 text-caption font-semibold text-soft"
                      >
                        {e.family}
                      </div>
                    </Show>
                    <div
                      id={"option-" + e.m.id}
                      role="option"
                      data-choice={e.m.id}
                      aria-selected={pressed(p.c.route.model === e.m.id)}
                      data-active={navigating() && i() === cursor() ? "yes" : undefined}
                      class="choiceItem grid min-h-12 cursor-pointer grid-cols-[minmax(0,1fr)_auto_52px] items-center gap-3 rounded-lg px-2.5 py-1.5 font-medium text-ink hover:bg-surface-hover aria-selected:bg-primary-soft aria-selected:text-primary data-[active=yes]:bg-surface-hover max-sm:gap-1.5 max-sm:text-caption"
                      onClick={() => select(e.m)}
                    >
                      <span class="break-words">
                        {e.label}
                        <span class="block text-caption font-normal text-soft">
                          {[contextLabel(e.m.context), e.quant, e.feed].filter(Boolean).join(" · ")}
                        </span>
                      </span>
                      <span class="text-caption font-normal text-soft max-[365px]:hidden">{e.kind}</span>
                      <span class="text-right text-caption font-normal text-soft tabular-nums">
                        {e.m.layers.length} 层
                      </span>
                    </div>
                  </>
                )}
              </For>
            </div>
          </Popover.Content>
        </Popover.Portal>
      </Popover>
    </div>
  )
}
