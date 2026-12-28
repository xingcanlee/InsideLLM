import { Popover } from "@kobalte/core/popover"
import { For, Show, createMemo, createSignal } from "solid-js"
import { ModelChooser } from "../ModelChooser"
import { label, nameOf, type Layer, type Model } from "../../domain/model"
import { Icon } from "../../visuals"
import { button, cn, subtleButton } from "../styles"
import { attentionColor, attentionWash } from "../tokens"

export function ModelBindPopover(p: {
  bound: boolean
  model: Model
  layer: Layer
  onBind: (m: Model, layerIdx: number) => void
  onUnbind: () => void
}) {
  const [open, setOpen] = createSignal(false)
  function bindLayer(m: Model, layerIdx: number) {
    p.onBind(m, layerIdx)
    setOpen(false)
  }

  function unbind() {
    p.onUnbind()
    setOpen(false)
  }

  return (
    <Popover open={open()} onOpenChange={setOpen} placement="bottom-end" gutter={6}>
      <Popover.Trigger
        aria-label="绑定模型与层"
        class={cn(
          button,
          "max-w-[220px] max-sm:max-w-[min(68vw,290px)] max-sm:px-2 [&>svg]:shrink-0 data-expanded:[&>svg]:rotate-180",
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

      <ModelChooser
        selected={p.model}
        header={
          <Show when={p.bound}>
            <div class="flex items-center justify-between gap-2 border-b border-line-subtle bg-primary-soft/50 px-3 py-2 text-caption">
              <span class="min-w-0 truncate text-body">
                已绑定 <b class="font-semibold text-ink">{nameOf(p.model)}</b> · {label(p.layer)}（
                {p.layer.attention}）
              </span>
              <button
                type="button"
                class={cn(subtleButton, "shrink-0 bg-paper px-2 py-1 text-primary hover:bg-surface-hover")}
                onClick={unbind}
              >
                切回自由探索
              </button>
            </div>
          </Show>
        }
        layers={(m) => (
          <LayerOptions
            model={m}
            current={p.bound && m === p.model ? p.layer : undefined}
            onPick={(i) => bindLayer(m, i)}
          />
        )}
      />
    </Popover>
  )
}

function LayerOptions(p: { model: Model; current?: Layer; onPick: (index: number) => void }) {
  const distinctAttentionLayers = createMemo(() => {
    const m = p.model
    const seen = new Set<string>()
    const picks: Layer[] = []
    for (const l of m.layers) {
      const key = `${l.attention}:${l.ratio}:${l.kv === l.index ? "prod" : l.kv !== null ? "reuse" : "std"}`
      if (!seen.has(key)) {
        seen.add(key)
        picks.push(l)
      }
    }
    return picks
  })

  return (
    <div class="bg-surface-subtle/60 px-3 py-2.5">
      <div class="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div class="text-caption font-semibold text-ink">{nameOf(p.model)} · 选择层</div>
        <div class="flex flex-wrap gap-1">
          <For each={distinctAttentionLayers()}>
            {(l) => (
              <button
                type="button"
                class="rounded-md border border-line bg-paper px-1.5 py-0.5 font-mono text-caption font-medium hover:border-line-strong"
                style={{ color: attentionColor(l.attention) }}
                onClick={() => p.onPick(l.index)}
              >
                L{l.index}·{l.attention}
              </button>
            )}
          </For>
        </div>
      </div>

      <div class="scroll-surface grid max-h-[164px] grid-cols-[repeat(auto-fill,minmax(50px,1fr))] gap-1 overflow-y-auto pr-0.5">
        <For each={p.model.layers}>
          {(l) => {
            const isCurrent = () => p.current === l
            const col = attentionColor(l.attention)
            const wash = attentionWash(l.attention)
            return (
              <button
                type="button"
                title={`L${l.index} · ${l.attention}${l.ratio ? ` (${l.ratio}:1)` : ""}${l.kv !== null && l.kv !== l.index ? ` · 复用 L${l.kv} KV` : ""}`}
                style={{
                  "background-color": isCurrent() ? col : wash,
                  "border-color": isCurrent() ? col : "var(--color-line)",
                  color: isCurrent() ? "var(--color-primary-fg)" : col,
                }}
                class={cn(
                  "flex flex-col items-center justify-center rounded-md border px-1 py-1 font-mono text-caption leading-tight transition-transform hover:brightness-95",
                  isCurrent() ? "font-bold shadow-xs" : "font-medium",
                )}
                onClick={() => p.onPick(l.index)}
              >
                <span>L{l.index}</span>
                <span class="text-caption">{l.attention}</span>
              </button>
            )
          }}
        </For>
      </div>
    </div>
  )
}
