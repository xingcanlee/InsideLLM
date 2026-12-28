import type { JSX } from "@solidjs/web"
import { Show } from "solid-js"
import { Icon } from "../visuals"
import { cn } from "./styles"

export function Disclosure(p: {
  label: string
  meta?: string
  ariaLabel?: string
  compact?: boolean
  class?: string
  data?: Record<`data-${string}`, string>
  children: JSX.Element
}) {
  return (
    <details {...p.data} class={cn("min-w-0 open:[&>summary>svg]:rotate-180", p.compact && "w-fit", p.class)}>
      <summary
        aria-label={p.ariaLabel}
        class={cn(
          "flex list-none items-center gap-1.5 rounded-md text-caption font-medium text-body select-none hover:bg-surface-subtle hover:text-primary focus-visible:text-primary focus-visible:-outline-offset-2 [&::-webkit-details-marker]:hidden [&>svg]:shrink-0",
          "motion-safe:transition-colors motion-safe:duration-160 motion-safe:ease-out motion-safe:[&>svg]:transition-transform motion-safe:[&>svg]:duration-160 motion-safe:[&>svg]:ease-out",
          p.compact ? "min-h-8 px-1" : "min-h-9 py-1 pointer-coarse:min-h-10",
        )}
      >
        <Icon name="chevronDown" />
        <span class="flex min-w-0 flex-wrap items-baseline gap-x-2 text-left">
          <span>{p.label}</span>
          <Show when={p.meta}>
            <span class="font-normal text-soft tabular-nums">{p.meta}</span>
          </Show>
        </span>
      </summary>
      {p.children}
    </details>
  )
}
