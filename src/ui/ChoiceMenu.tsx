import { cn, trigger } from "./styles"
import { Select } from "@kobalte/core/select"
import { Icon } from "../visuals"

type Choice = { id: string; label: string; detail?: string }

export function ChoiceMenu(p: {
  label: string
  value: string
  onSelect: (id: string) => void
  choices: Choice[]
}) {
  const chosen = () => p.choices.find((c) => c.id === p.value)
  return (
    <Select<Choice>
      class="conditionMenu"
      options={p.choices}
      value={chosen()}
      onChange={(v) => {
        if (v && v.id !== p.value) p.onSelect(v.id)
      }}
      optionValue="id"
      optionTextValue="label"

      placement="bottom-start"
      gutter={6}
      sameWidth={false}
      modal={false}
      itemComponent={(props) => (
        <Select.Item
          class="choiceItem group flex min-h-9 cursor-pointer items-center gap-2 rounded-lg px-2.5 outline-none select-none data-highlighted:bg-slate-100 data-selected:bg-blue-50 data-selected:font-semibold data-selected:text-primary data-selected:data-highlighted:bg-blue-100 pointer-coarse:min-h-11"
          item={props.item}
          data-choice={props.item.rawValue.id}
        >
          <Select.ItemLabel>{props.item.rawValue.label}</Select.ItemLabel>
          <span class={cn("choiceCheck order-1 flex w-4 justify-center text-primary", "ml-auto")}>
            <Select.ItemIndicator>
              <svg width="16" height="16" viewBox="0 0 20 20" aria-hidden="true">
                <path
                  d="M4 10l4 4 8-9"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="2"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                />
              </svg>
            </Select.ItemIndicator>
          </span>
          {props.item.rawValue.detail && (
            <span class="choiceDetail ml-auto text-xs font-medium text-soft group-data-selected:text-primary">
              {props.item.rawValue.detail}
            </span>
          )}
        </Select.Item>
      )}
    >
      <Select.Trigger
        class={cn(trigger, "choiceTrigger [&>span]:truncate", "h-8 min-w-20 text-[13px]")}
        aria-label={p.label}
      >
        <Select.Value<Choice>>{(v) => v.selectedOption()?.label}</Select.Value>
        <Icon name="next" />
      </Select.Trigger>
      <Select.Portal>
        <Select.Content
          class={cn(
            "choicePopup z-50 rounded-xl border border-line bg-white text-sm font-medium text-ink shadow-[0_12px_36px_-8px_#1c33522b,0_3px_8px_#1b38630a] outline-none",
            "w-[106px] p-1",
          )}
        >
          <Select.Listbox
            class="scroll-surface max-h-[min(630px,var(--kb-popper-content-available-height,70dvh)-16px)] scroll-stable overflow-y-auto overscroll-contain outline-none"
            aria-label={p.label}
          />
        </Select.Content>
      </Select.Portal>
    </Select>
  )
}
