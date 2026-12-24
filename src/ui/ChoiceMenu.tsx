import { cn, trigger } from "./styles"
import { Select } from "@kobalte/core/select"
import { createMemo, createSignal, Show } from "solid-js"
import { Icon } from "../visuals"

export type Choice = { id: string; label: string; detail?: string }

export function ChoiceMenu(p: {
  label: string
  value: string
  onSelect: (id: string) => void
  choices: Choice[]
  class?: string
  triggerClass?: string
  popupClass?: string
  sameWidth?: boolean
  searchable?: boolean
}) {
  const [query, setQuery] = createSignal("")
  const chosen = () => p.choices.find((c) => c.id === p.value)
  const filtered = createMemo(() => {
    const q = query().trim().toLowerCase()
    if (!p.searchable || !q) return p.choices
    return p.choices.filter(
      (c) => c.label.toLowerCase().includes(q) || (c.detail?.toLowerCase().includes(q) ?? false),
    )
  })
  const selectedText = () => {
    const opt = chosen()
    return opt?.detail ? `${opt.label} · ${opt.detail}` : (opt?.label ?? "")
  }
  return (
    <Select<Choice>
      class={cn("conditionMenu", p.class)}
      options={filtered()}
      value={chosen()}
      onChange={(v) => {
        if (v && v.id !== p.value) p.onSelect(v.id)
      }}
      onOpenChange={(open) => {
        if (!open) setQuery("")
      }}
      disallowTypeAhead={p.searchable}
      optionValue="id"
      optionTextValue="label"
      placement="bottom-start"
      gutter={6}
      sameWidth={p.sameWidth ?? false}
      modal={false}
      itemComponent={(props) => (
        <Select.Item
          class="choiceItem group flex min-h-8 cursor-pointer items-center gap-2 rounded-lg px-2.5 py-1.5 text-caption text-body outline-none select-none data-highlighted:bg-surface-hover data-highlighted:text-ink data-selected:bg-primary-soft data-selected:font-semibold data-selected:text-primary pointer-coarse:min-h-10"
          item={props.item}
          data-choice={props.item.rawValue.id}
        >
          <Select.ItemLabel
            class={cn(props.item.rawValue.detail && "min-w-8 font-mono text-caption font-semibold")}
          >
            {props.item.rawValue.label}
          </Select.ItemLabel>
          {props.item.rawValue.detail && (
            <span class="choiceDetail truncate text-caption font-normal text-soft group-data-selected:text-primary/80">
              {props.item.rawValue.detail}
            </span>
          )}
          <span class="choiceCheck ml-auto flex w-4 shrink-0 justify-center text-primary">
            <Select.ItemIndicator>
              <svg width="14" height="14" viewBox="0 0 20 20" aria-hidden="true">
                <path
                  d="M4 10.5l4 4 8-9"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="2.1"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                />
              </svg>
            </Select.ItemIndicator>
          </span>
        </Select.Item>
      )}
    >
      <Select.Trigger
        class={cn(trigger, "choiceTrigger [&>span]:truncate", "h-8 min-w-20 text-ui", p.triggerClass)}
        aria-label={p.label}
        data-value={p.value}
      >
        <span>{selectedText()}</span>
        <Icon name="next" />
      </Select.Trigger>
      <Select.Portal>
        <Select.Content
          class={cn(
            "choicePopup z-50 rounded-xl border border-line bg-paper text-caption font-medium text-ink shadow-[0_12px_32px_-8px_rgb(15_23_42/0.18),0_2px_6px_rgb(15_23_42/0.08)] outline-none",
            p.sameWidth ? "w-full min-w-[188px] p-1" : "w-[106px] p-1",
            p.popupClass,
          )}
        >
          <Show when={p.searchable}>
            <div class="mb-1 border-b border-line-subtle p-1">
              <label class="flex items-center gap-1.5 rounded-md border border-line bg-surface-subtle px-2 py-1 text-soft focus-within:border-primary focus-within:bg-paper focus-within:ring-2 focus-within:ring-primary/15">
                <Icon name="search" />
                <input
                  type="search"
                  aria-label={`搜索${p.label}`}
                  placeholder="搜索…"
                  class="min-w-0 flex-1 bg-transparent text-caption text-ink outline-none placeholder:text-soft focus-visible:outline-none"
                  value={query()}
                  onInput={(e) => setQuery(e.currentTarget.value)}
                  onPointerDown={(e) => e.stopPropagation()}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") return
                    e.stopPropagation()
                  }}
                />
              </label>
            </div>
          </Show>
          <Select.Listbox
            class="scroll-surface max-h-[min(320px,var(--kb-popper-content-available-height,65dvh)-16px)] scroll-stable overflow-y-auto overscroll-contain outline-none"
            aria-label={p.label}
          />
          <Show when={p.searchable && !filtered().length}>
            <p class="py-4 text-center text-caption text-soft">无匹配项</p>
          </Show>
        </Select.Content>
      </Select.Portal>
    </Select>
  )
}
