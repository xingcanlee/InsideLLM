import { Popover } from "@kobalte/core/popover"
import { For, Show, createSignal, onCleanup } from "solid-js"
import { ModelChooser } from "../ModelChooser"
import { label, nameOf, type Layer, type Model } from "../../domain/model"
import { Icon } from "../../visuals"
import { button, cn, subtleButton } from "../styles"
import { attentionColor, attentionWash } from "../tokens"

const action = cn(subtleButton, "shrink-0 bg-transparent px-1.5 text-primary pointer-coarse:min-h-11")

export function ModelBindPopover(p: {
  bound: boolean
  model: Model
  layer: Layer
  onBind: (m: Model, layerIdx: number) => void
  onUnbind: () => void
}) {
  const [open, setOpen] = createSignal(false)
  return (
    <Popover open={open()} onOpenChange={setOpen} placement="bottom-end" gutter={6}>
      <Popover.Trigger
        aria-label="绑定模型与层"
        class={cn(
          button,
          "max-w-[280px] min-w-0 max-sm:px-2 [&>svg]:shrink-0 data-expanded:[&>svg]:rotate-180",
          p.bound && "border-primary-border bg-primary-soft text-primary",
        )}
        title={p.bound ? `${nameOf(p.model)} · ${label(p.layer)}` : undefined}
      >
        <span class="truncate">{p.bound ? nameOf(p.model) : "绑定模型"}</span>
        <Show when={p.bound}>
          <span class="shrink-0">{label(p.layer)}</span>
        </Show>
        <Icon name="chevronDown" />
      </Popover.Trigger>

      <Show when={open()}>
        <ModelChooser
          selected={p.bound ? p.model : undefined}
          layers={(m, browse) => (
            <LayerOptions
              model={m}
              current={p.bound && m === p.model ? p.layer : undefined}
              onBrowse={browse}
              onPick={(i) => {
                setOpen(false)
                p.onBind(m, i)
              }}
              onUnbind={() => {
                setOpen(false)
                p.onUnbind()
              }}
            />
          )}
        />
      </Show>
    </Popover>
  )
}

// A mechanism can recur in separate runs. Only report a range when it has no gaps.
function layerGroups(layers: Layer[]) {
  const kinds = [...new Set(layers.map((l) => l.attention))]
  return kinds.map((kind) => {
    const members = layers.filter((l) => l.attention === kind)
    const first = members[0],
      last = members.at(-1)!
    const contiguous = last.index - first.index + 1 === members.length
    const scope =
      members.length === 1
        ? label(first)
        : contiguous
          ? label(first) + "–" + label(last)
          : members.length + " 层"
    return { kind, scope, contiguous }
  })
}

// Same-hue mechanisms (e.g. SWA and HCA) still need distinct keys on touch screens.
const marks = ["rounded-full bg-current", "bg-current", "rounded-full border-[1.5px] border-current"]
function Mark(p: { index: number }) {
  return <span aria-hidden="true" class={cn("size-1.5 shrink-0", marks[p.index])} />
}

function LayerOptions(p: {
  model: Model
  current?: Layer
  onPick: (index: number) => void
  onBrowse: () => void
  onUnbind: () => void
}) {
  // ModelChooser keys this view by the explicitly chosen model.
  const layers = p.model.layers
  const groups = layerGroups(layers)
  const single = groups.length === 1
  const mixed = groups.some((g) => !g.contiguous)
  const [cursor, setCursor] = createSignal(p.current?.index ?? 0)
  let grid!: HTMLDivElement
  function focus(index: number) {
    const target = grid.querySelectorAll("button")[index]
    if (!target) return
    setCursor(index)
    target.focus({ preventScroll: true })
    target.scrollIntoView({ block: "nearest" })
  }
  const frame = requestAnimationFrame(() => focus(cursor()))
  onCleanup(() => cancelAnimationFrame(frame))

  return (
    <>
      <div class="shrink-0 px-3 pt-2 pb-2.5">
        <div class="flex items-center justify-between gap-2">
          <h3 class="min-w-0 text-ui font-semibold wrap-anywhere">
            <Show when={!p.current} fallback={<span class="sm:hidden">{nameOf(p.model)}</span>}>
              {nameOf(p.model)}
            </Show>
            <span
              class={cn(
                "block",
                p.current
                  ? "max-sm:text-caption max-sm:font-normal max-sm:text-soft"
                  : "text-caption font-normal text-soft",
              )}
            >
              选择层 · {single ? groups[0].kind + " · " : ""}
              {layers.length} 层
            </span>
          </h3>
          <button type="button" class={action} onClick={p.onBrowse}>
            {p.current ? "更换模型" : "返回模型列表"}
          </button>
        </div>
        <Show when={!single}>
          <div class="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-caption tabular-nums">
            <For each={groups}>
              {(group, i) => (
                <span class="inline-flex items-center gap-1.5" style={{ color: attentionColor(group.kind) }}>
                  <Show when={mixed}>
                    <Mark index={i()} />
                  </Show>
                  <b class="font-medium">{group.kind}</b> {group.scope}
                </span>
              )}
            </For>
          </div>
        </Show>
      </div>
      <div
        ref={grid}
        role="group"
        aria-label={nameOf(p.model) + " 选择层"}
        class="mx-2.5 mb-2 scroll-surface grid min-h-0 grid-cols-[repeat(auto-fill,minmax(44px,1fr))] gap-1 overflow-y-auto overscroll-contain px-0.5 py-1"
      >
        <For each={layers}>
          {(l) => {
            const detail = `L${l.index} · ${l.attention}${l.ratio ? ` (${l.ratio}:1)` : ""}${l.kv !== null && l.kv !== l.index ? ` · 复用 L${l.kv} KV` : ""}`
            const color = attentionColor(l.attention)
            const active = () => p.current === l
            return (
              <button
                type="button"
                title={detail}
                aria-label={detail}
                aria-current={active() ? "true" : undefined}
                tabindex={cursor() === l.index ? 0 : -1}
                style={{
                  "background-color": active()
                    ? color
                    : single
                      ? "var(--color-surface-subtle)"
                      : attentionWash(l.attention),
                  color: active() ? "var(--color-primary-fg)" : single ? "var(--color-body)" : color,
                }}
                class="inline-flex min-h-9 items-center justify-center gap-1 rounded-md font-mono text-caption font-medium hover:ring-1 hover:ring-primary-border hover:ring-inset focus-visible:-outline-offset-2 aria-current:font-bold aria-current:focus-visible:outline-primary-fg pointer-coarse:min-h-11"
                onKeyDown={(e) => {
                  if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.isComposing) return
                  const columns = getComputedStyle(grid).gridTemplateColumns.split(" ").length
                  const next = {
                    ArrowRight: l.index + 1,
                    ArrowLeft: l.index - 1,
                    ArrowUp: l.index - columns,
                    ArrowDown: l.index + columns,
                    Home: 0,
                    End: layers.length - 1,
                  }[e.key]
                  if (next === undefined) return
                  e.preventDefault()
                  focus(next)
                }}
                onClick={() => p.onPick(l.index)}
              >
                <Show when={mixed}>
                  <Mark index={groups.findIndex((g) => g.kind === l.attention)} />
                </Show>
                {label(l)}
              </button>
            )
          }}
        </For>
      </div>
      <Show when={p.current}>
        <div class="shrink-0 border-t border-line-subtle px-2 py-1">
          <button type="button" class={action} onClick={p.onUnbind}>
            切回自由探索
          </button>
        </div>
      </Show>
    </>
  )
}
