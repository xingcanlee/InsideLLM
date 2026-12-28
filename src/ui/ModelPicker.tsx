import { Popover } from "@kobalte/core/popover"
import { createSignal } from "solid-js"
import type { Controller } from "../controller"
import { nameOf, type Model } from "../domain/model"
import { Icon } from "../visuals"
import { cn, trigger } from "./styles"
import { ModelChooser } from "./ModelChooser"

export function ModelPicker(p: { c: Controller }) {
  const [open, setOpen] = createSignal(false)
  function select(m: Model) {
    setOpen(false)
    if (p.c.route.view === "home" || m.id !== p.c.route.model) p.c.overview(m)
  }
  return (
    <div class="modelMenu ml-5 min-w-0 max-sm:ml-0 max-sm:flex-1">
      <Popover open={open()} onOpenChange={setOpen} placement="bottom-start" gutter={6}>
        <Popover.Trigger
          aria-label="选择模型"
          title={p.c.route.view === "home" ? "选择模型" : nameOf(p.c.model())}
          class={cn(trigger, "modelName max-sm:gap-1 max-sm:px-1.5 max-sm:text-caption sm:min-w-[245px]")}
        >
          <span class="truncate">{p.c.route.view === "home" ? "选择模型" : nameOf(p.c.model())}</span>
          <Icon name="next" />
        </Popover.Trigger>
        <ModelChooser selected={p.c.route.view === "home" ? undefined : p.c.model()} onSelect={select} />
      </Popover>
    </div>
  )
}
