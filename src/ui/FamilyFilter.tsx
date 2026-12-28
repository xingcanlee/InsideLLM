import { createEffect, createSignal, For, Show } from "solid-js"
import { groups } from "../domain/catalog"
import { pressed } from "../domain/model"
import { Icon } from "../visuals"
import { cn, iconButton, segmented, segmentedItem } from "./styles"

const families = ["", ...groups]

export function FamilyFilter(p: {
  value: string
  onSelect: (family: string) => void
  variant: "index" | "picker" | "matrix"
}) {
  const index = p.variant === "index"
  let frame!: HTMLDivElement, viewport!: HTMLDivElement, track!: HTMLDivElement
  const [overflow, setOverflow] = createSignal(false)
  const [start, setStart] = createSignal(true)
  const [end, setEnd] = createSignal(false)
  function edges() {
    setStart(viewport.scrollLeft <= 1)
    setEnd(viewport.scrollLeft + viewport.clientWidth >= viewport.scrollWidth - 1)
  }
  function reveal(button: HTMLElement) {
    const left = button.offsetLeft,
      right = left + button.offsetWidth
    if (left < viewport.scrollLeft) viewport.scrollLeft = left
    else if (right > viewport.scrollLeft + viewport.clientWidth)
      viewport.scrollLeft = right - viewport.clientWidth
  }
  createEffect(
    () => p.value,
    () => {
      // The frame's content box excludes padding and remains independent of the arrows.
      // Commit after layout because showing the arrows resizes the observed viewport.
      let available = 0,
        pending = 0
      const observer = new ResizeObserver((entries) => {
        for (const entry of entries) if (entry.target === frame) available = entry.contentRect.width
        cancelAnimationFrame(pending)
        pending = requestAnimationFrame(() => {
          setOverflow(track.offsetWidth > Math.round(available))
          const active = track.querySelector<HTMLElement>('[aria-pressed="true"]')
          if (active) reveal(active)
          edges()
        })
      })
      for (const el of [frame, viewport, track]) observer.observe(el)
      return () => {
        observer.disconnect()
        cancelAnimationFrame(pending)
      }
    },
  )
  function pager(back: boolean) {
    return (
      <Show when={overflow()}>
        <button
          type="button"
          class={cn(iconButton, "size-7")}
          aria-label={back ? "向前浏览系列" : "向后浏览系列"}
          disabled={back ? start() : end()}
          onClick={() => viewport.scrollBy({ left: (back ? -1 : 1) * viewport.clientWidth * 0.8 })}
        >
          <Icon name={back ? "back" : "next"} />
        </button>
      </Show>
    )
  }
  return (
    <div
      ref={frame}
      role="group"
      aria-label="按模型系列筛选"
      class={cn(
        "flex max-w-full min-w-0 items-center",
        index ? "max-sm:w-full" : cn(segmented, "flex shrink"),
        p.variant === "picker" && "mt-2 w-full",
        p.variant === "matrix" && "max-sm:order-last max-sm:w-full",
      )}
    >
      {pager(true)}
      <div
        ref={viewport}
        onScroll={edges}
        class="min-w-0 flex-1 [scrollbar-width:none] overflow-x-auto overscroll-x-contain"
      >
        <div
          ref={track}
          class={cn(
            "relative flex w-max min-w-full items-center",
            index ? "gap-6 max-sm:justify-between max-sm:gap-2" : "gap-0.5 p-px",
          )}
        >
          <For each={families}>
            {(family) => (
              <button
                type="button"
                aria-pressed={pressed(family === p.value)}
                class={cn(
                  "shrink-0 whitespace-nowrap focus-visible:-outline-offset-2",
                  index
                    ? "rounded-t-sm border-b-2 border-transparent py-3 text-ui font-medium text-soft hover:text-ink focus-visible:outline-offset-[-3px] aria-pressed:border-primary aria-pressed:font-semibold aria-pressed:text-primary max-sm:text-caption"
                    : cn(segmentedItem, "grow px-2 py-1.5", p.variant === "picker" && "px-1.5 py-1"),
                )}
                onFocus={(e) => reveal(e.currentTarget)}
                onClick={() => p.onSelect(family)}
              >
                {family || "全部"}
              </button>
            )}
          </For>
        </div>
      </div>
      {pager(false)}
    </div>
  )
}
