import { onCleanup } from "solid-js"
import { pressed } from "../domain/model"

// The content can shrink on selection. Keep just enough of its tail to
// preserve the current viewport, including when the page scrolls on mobile.
export function StableTabs(p: {
  labels: readonly string[]
  active: number
  select: (index: number) => void
  panelId: string
  label: string
}) {
  let reserved: HTMLElement | undefined
  let observer: ResizeObserver | undefined
  function release() {
    observer?.disconnect()
    observer = undefined
    reserved?.style.removeProperty("min-block-size")
    reserved = undefined
    window.removeEventListener("resize", release)
  }
  onCleanup(release)
  function choose(button: HTMLButtonElement, index: number) {
    if (index === p.active) return
    const content = button.closest<HTMLElement>("[data-tab-content]")
    const scroller = content?.parentElement
    if (content && scroller) {
      const page = getComputedStyle(scroller).overflowY === "visible"
      const offset = page ? window.scrollY : scroller.scrollTop
      const bottom = page ? window.innerHeight : scroller.getBoundingClientRect().top + scroller.clientHeight
      const required = Math.ceil(bottom - content.getBoundingClientRect().top)
      release()
      if (offset > 0 && required > 0) {
        reserved = content
        content.style.minBlockSize = required + "px"
        const width = scroller.clientWidth
        observer = new ResizeObserver(() => {
          if (scroller.clientWidth !== width) release()
        })
        observer.observe(scroller)
        window.addEventListener("resize", release)
      }
    }
    p.select(index)
  }
  return (
    <nav aria-label={p.label} class="flex gap-5 border-b border-line bg-surface-subtle/40 px-5 max-xl:px-3.5">
      {p.labels.map((label, index) => (
        <button
          class="-mb-px min-w-8 border-b-2 border-transparent py-3 text-ui font-medium text-soft hover:text-ink aria-pressed:border-primary aria-pressed:font-semibold aria-pressed:text-primary"
          aria-pressed={pressed(p.active === index)}
          aria-controls={p.panelId}
          aria-keyshortcuts="ArrowLeft ArrowRight Home End"
          onKeyDown={(e) => {
            if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.isComposing) return
            const n = p.labels.length
            const next = { ArrowLeft: (index + n - 1) % n, ArrowRight: (index + 1) % n, Home: 0, End: n - 1 }[
              e.key
            ]
            if (next === undefined) return
            e.preventDefault()
            const target = e.currentTarget.parentElement!.querySelectorAll("button")[next]
            target.focus({ preventScroll: true })
            choose(target, next)
          }}
          onClick={(e) => choose(e.currentTarget, index)}
        >
          {label}
        </button>
      ))}
    </nav>
  )
}
