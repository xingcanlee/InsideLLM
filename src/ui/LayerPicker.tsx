import { cn, trigger, button, dialogStyle, dialogHeader, iconButton, inputStyle } from "./styles"
import { accentColor, badgeStyle } from "./tokens"
import { createMemo, createSignal, For } from "solid-js"
import { describeLayer } from "../domain/overview"
import { moeName, label, nameOf, pressed, type Layer } from "../domain/model"
import type { View } from "../controller"
import { Icon } from "../visuals"

const filterChip =
  "inline-flex items-center justify-center gap-1.5 rounded-lg border border-transparent bg-surface-subtle px-2.5 py-1 text-caption font-medium text-body hover:bg-surface-hover hover:text-ink aria-pressed:border-primary-border aria-pressed:bg-primary-soft aria-pressed:text-primary max-sm:min-h-9"

const layerCard =
  "flex min-h-11 w-full items-center gap-2 rounded-lg border border-line bg-paper px-2.5 py-2 text-left text-caption font-medium text-body shadow-2xs hover:border-line-strong hover:bg-surface-hover hover:text-ink aria-pressed:border-primary-border aria-pressed:bg-primary-soft aria-pressed:text-primary max-sm:min-h-11"

type LayerItem = ReturnType<typeof describeLayer>

function matchReason(item: LayerItem, raw: string): string | null {
  const q = raw.trim().toLowerCase()
  if (!q || item.name.toLowerCase().includes(q)) return null
  const detail = item.details.find((d) => d && d.toLowerCase().includes(q))
  if (detail) return detail
  const tag = item.tags.find((t) => t.toLowerCase().includes(q))
  if (tag && !item.secondary.toLowerCase().includes(q)) return tag
  return null
}

function secondaryBadge(item: LayerItem) {
  const key = item.sharing.publishes ? "生成候选池" : item.layer.hash ? "Hash" : item.secondary
  return badgeStyle(key)
}

export function LayerPicker(p: View) {
  const { m, l } = p.ctx
  const [filter, setFilter] = createSignal("全部")
  const [query, setQuery] = createSignal("")
  let dialog!: HTMLDialogElement
  const items = [...m.layers, ...m.draft].map((layer) => describeLayer(m, layer))
  const filters = ["全部", ...new Set(items.flatMap((item) => item.tags))]
  const matches = createMemo(() =>
    items.filter(
      (item) =>
        (filter() === "全部" || item.tags.includes(filter())) &&
        item.text.includes(query().trim().toLowerCase()),
    ),
  )
  function choose(target: Layer) {
    dialog.close()
    p.c.selectLayer(target)
  }
  function open() {
    setFilter(p.c.route.view === "model" ? p.c.highlight() : "全部")
    setQuery("")
    dialog.showModal()
    dialog.querySelector("input")?.focus({ preventScroll: true })
  }
  return (
    <>
      <div class="flex items-center">
        {p.c.route.view === "module" && (
          <button
            class={cn(
              trigger,
              "layerBack rounded-r-none border-r-0 whitespace-nowrap text-primary hover:bg-primary-soft max-sm:px-1.5 max-sm:text-ui",
            )}
            title="返回层图"
            onClick={() => p.c.jump(l)}
          >
            {(l.draft ? "Stage " : "Layer ") + l.index}
          </button>
        )}
        <button
          class={cn(
            trigger,
            "pickLayer whitespace-nowrap max-sm:gap-1 max-sm:px-2 max-sm:text-ui",
            p.c.route.view === "model" && "gap-1.5 px-2.5 text-ui",
            p.c.route.view === "module" && "w-auto rounded-l-none px-1.5 max-sm:px-1",
          )}
          aria-haspopup="dialog"
          aria-label="按机制选择层"
          onClick={open}
        >
          {p.c.route.view === "model" ? (
            <>
              <span class="inline-flex shrink-0 text-soft">
                <Icon name="search" />
              </span>
              <span>查找层</span>
            </>
          ) : (
            <>
              {p.c.route.view === "layer" && (l.draft ? "Stage " : "Layer ") + l.index}
              <Icon name="next" />
            </>
          )}
        </button>
      </div>
      <dialog
        ref={dialog}
        onKeyDown={(e) => {
          if (e.key === "Escape" && !e.isComposing) {
            e.preventDefault()
            e.stopPropagation()
            dialog.close()
          }
        }}
        class={cn(dialogStyle, "pickerDialog h-[min(740px,88dvh)] w-[min(740px,94vw)]")}
        aria-label="按机制选择层"
      >
        <div class={cn(dialogHeader, "graphBar justify-between")}>
          <b>{nameOf(m)}</b>
          <button class={iconButton} aria-label="关闭选层" onClick={() => dialog.close()}>
            <Icon name="close" />
          </button>
        </div>
        <div class="pickerBody flex h-[calc(100%-54px)] flex-col px-4 pb-4 max-sm:scroll-surface max-sm:overflow-y-scroll">
          <input
            class={cn(inputStyle, "mt-3.5 mb-2.5 w-full py-2 text-prose")}
            type="search"
            aria-label="搜索层或机制"
            value={query()}
            placeholder="搜索层号、机制或复用类型"
            onInput={(e) => setQuery(e.currentTarget.value)}
          />
          <div class="filterList flex flex-wrap gap-1.5">
            {filters.map((f) => (
              <button
                class={filterChip}
                aria-pressed={pressed(filter() === f)}
                onClick={() => {
                  setFilter(f)
                  if (p.c.route.view === "model") p.c.setHighlight(f)
                }}
              >
                {f !== "全部" && (
                  <i
                    aria-hidden="true"
                    class="size-2 shrink-0 rounded-[2px]"
                    style={{ background: accentColor(f) }}
                  />
                )}
                {f}
              </button>
            ))}
          </div>
          <div class="pickList mt-2 min-h-0 flex-1 overflow-auto overscroll-contain max-sm:flex-none max-sm:overflow-visible sm:scroll-surface sm:scroll-stable sm:pr-1">
            {!matches().length && (
              <div class="grid justify-items-center gap-3 py-8 text-ui text-soft">
                <p role="status">未找到对应层</p>
                <button
                  class={button}
                  onClick={() => {
                    setQuery("")
                    setFilter("全部")
                    p.c.setHighlight("全部")
                    dialog.querySelector("input")?.focus()
                  }}
                >
                  清除筛选
                </button>
              </div>
            )}
            {[false, true].map((draft) => {
              const group = createMemo(() => matches().filter((i) => i.layer.draft === draft))
              return (
                <>
                  {!!group().length && (
                    <section class="mb-3">
                      <div class="mb-1 flex h-8 items-center justify-between">
                        <h2 class="text-caption font-semibold text-soft tabular-nums" aria-live="polite">
                          {draft ? "DSpark Draft 阶段" : "主干层"} {group().length}
                        </h2>
                        {filter() !== "全部" && group()[0] === matches()[0] && (
                          <button
                            class={cn(button, "px-2.5 py-1 text-primary")}
                            onClick={() => {
                              dialog.close()
                              p.c.overview()
                              p.c.setHighlight(filter())
                            }}
                          >
                            全景高亮
                          </button>
                        )}
                      </div>
                      <div class="grid grid-cols-[repeat(auto-fit,minmax(min(300px,100%),1fr))] gap-1.5">
                        <For each={group()}>
                          {(item) => {
                            const reason = () => matchReason(item, query())
                            const swatch = accentColor(item.layer.draft ? "DSpark" : item.layer.attention)
                            const tagStyle = item.secondary ? secondaryBadge(item) : null
                            return (
                              <button
                                class={layerCard}
                                aria-pressed={pressed(p.c.route.view !== "model" && item.layer === l)}
                                onClick={() => choose(item.layer)}
                              >
                                <i
                                  aria-hidden="true"
                                  class="size-2 shrink-0 rounded-[2px]"
                                  style={{ background: swatch }}
                                />
                                <b class="shrink-0 font-mono text-ui font-semibold text-ink">
                                  {label(item.layer)}
                                </b>
                                <span class="min-w-0 flex-1">
                                  <span class="block truncate">
                                    {item.layer.ple ? "PLE / " : item.layer.memory ? "Engram / " : ""}
                                    {item.layer.attention} / {item.layer.experts ? moeName(m) : "Dense"}
                                  </span>
                                  {reason() && (
                                    <span class="block truncate text-caption font-normal text-soft">
                                      匹配：{reason()}
                                    </span>
                                  )}
                                </span>
                                {item.secondary && tagStyle && (
                                  <small
                                    class="ml-auto shrink-0 rounded-md border px-1.5 py-0.5 text-caption font-medium"
                                    style={{
                                      color: tagStyle.color,
                                      background: tagStyle.bg,
                                      "border-color": tagStyle.border,
                                    }}
                                  >
                                    {item.secondary}
                                  </small>
                                )}
                              </button>
                            )
                          }}
                        </For>
                      </div>
                    </section>
                  )}
                </>
              )
            })}
          </div>
        </div>
      </dialog>
    </>
  )
}
