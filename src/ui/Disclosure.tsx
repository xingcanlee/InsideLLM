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
    <details
      {...p.data}
      class={cn(
        "min-w-0 open:[&>summary]:text-primary open:[&>summary>svg]:rotate-0",
        p.compact && "w-fit",
        p.class,
      )}
    >
      <summary
        aria-label={p.ariaLabel}
        class={cn(
          "flex list-none items-start gap-1.5 rounded-md text-caption leading-5 font-medium text-body select-none hover:bg-surface-subtle hover:text-primary focus-visible:text-primary focus-visible:-outline-offset-2 [&::-webkit-details-marker]:hidden [&>svg]:mt-0.5 [&>svg]:size-4 [&>svg]:shrink-0 [&>svg]:-rotate-90",
          "motion-safe:transition-colors motion-safe:duration-160 motion-safe:ease-out motion-safe:[&>svg]:transition-transform motion-safe:[&>svg]:duration-160 motion-safe:[&>svg]:ease-out",
          p.compact ? "px-1 py-1.5" : "py-2 pointer-coarse:py-2.5",
        )}
      >
        <Icon name="chevronDown" />
        <span class="flex min-w-0 flex-wrap items-baseline gap-x-2 text-left wrap-anywhere">
          <span>{p.label}</span>
          <Show when={p.meta}>
            <span class="font-normal text-soft tabular-nums">{p.meta}</span>
          </Show>
        </span>
      </summary>
      {/* Match the chevron width and the gap before the label. */}
      {p.compact ? p.children : <div class="ml-5.5 min-w-0 pt-1 pb-3">{p.children}</div>}
    </details>
  )
}
