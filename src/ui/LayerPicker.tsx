import { cn, trigger, button, dialogStyle, dialogHeader, iconButton } from "./styles"
import { createMemo, createSignal, For } from "solid-js"
import { describeLayer } from "../domain/overview"
import { moeName, label, nameOf, pressed, type Layer } from "../domain/model"
import type { View } from "../controller"
import { Icon } from "../visuals"

const choice = cn(
  button,
  "aria-pressed:border-primary aria-pressed:bg-blue-50 aria-pressed:text-primary max-sm:min-h-9",
)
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
  }
  return (
    <>
      <h1 class="flex items-center">
        {p.c.route.view === "module" && (
          <button
            class={cn(
              trigger,
              "layerBack rounded-r-none border-r-0 whitespace-nowrap text-primary hover:bg-blue-50 max-sm:px-1.5 max-sm:text-[13px]",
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
            "pickLayer whitespace-nowrap max-sm:gap-1 max-sm:px-2 max-sm:text-[13px]",
            p.c.route.view === "module" && "w-auto rounded-l-none px-1.5 max-sm:px-1",
          )}
          aria-haspopup="dialog"
          aria-label="按机制选择层"
          onClick={open}
        >
          {p.c.route.view === "module"
            ? null
            : p.c.route.view === "model"
              ? "查找层"
              : (l.draft ? "Stage " : "Layer ") + l.index}
          <Icon name="next" />
        </button>
      </h1>
      <dialog
        ref={dialog}
        onKeyDown={(e) => {
          if (e.key === "Escape" && !e.isComposing) {
            e.preventDefault()
            e.stopPropagation()
            dialog.close()
          }
        }}
        class={cn(
          dialogStyle,
          "pickerDialog w-[min(740px,94vw)]",
          matches().length ? "h-[min(740px,88dvh)]" : "mt-[max(6dvh,calc(50dvh-370px))] h-[min(410px,88dvh)]",
        )}
        aria-label="按机制选择层"
      >
        <div class={cn(dialogHeader, "graphBar justify-between")}>
          <b>{nameOf(m)}</b>
          <button class={iconButton} aria-label="关闭选层" onClick={() => dialog.close()}>
            <Icon name="close" />
          </button>
        </div>
        <div class="pickerBody flex h-[calc(100%-54px)] flex-col px-3.5 pb-3.5 max-sm:scroll-surface max-sm:scroll-stable max-sm:overflow-y-auto">
          <input
            class="mt-3.5 mb-2.5 w-full rounded-lg border border-line px-3 py-2 text-base"
            type="search"
            aria-label="搜索层或机制"
            value={query()}
            placeholder="搜索层号、机制、角色"
            onInput={(e) => setQuery(e.currentTarget.value)}
          />
          <div class="filterList flex flex-wrap gap-1">
            {filters.map((f) => (
              <button
                class={cn(choice, "border-transparent px-2 text-soft")}
                aria-pressed={pressed(filter() === f)}
                onClick={() => {
                  setFilter(f)
                  if (p.c.route.view === "model") p.c.setHighlight(f)
                }}
              >
                {f}
              </button>
            ))}
          </div>
          <div class="my-3 flex items-center justify-between gap-2 text-xs text-soft" aria-live="polite">
            <span>
              主干层 {matches().filter((i) => !i.layer.draft).length}
              {m.spark && ` · DSpark 草稿阶段 ${matches().filter((i) => i.layer.draft).length}`}
            </span>
            {filter() !== "全部" && (
              <button
                class={cn(button, "text-primary")}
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
          <div class="pickList min-h-0 flex-1 overflow-auto overscroll-contain max-sm:flex-none max-sm:overflow-visible sm:scroll-surface sm:scroll-stable sm:pr-1">
            {!matches().length && (
              <div class="grid justify-items-center gap-3 py-4 text-soft">
                <p>未找到对应层，请调整关键词或筛选条件。</p>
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
              const group = () => matches().filter((i) => i.layer.draft === draft)
              return (
                <>
                  {!!group().length && (
                    <section class="mb-3">
                      <h2 class="mb-2 text-xs text-soft">{draft ? "DSpark 草稿阶段" : "主干层"}</h2>
                      <div class="grid grid-cols-[repeat(auto-fit,minmax(min(300px,100%),1fr))] gap-1.5">
                        <For each={group()}>
                          {(item) => (
                            <button
                              class={cn(choice, "min-h-11 justify-start gap-1.5 p-2 font-medium")}
                              aria-pressed={pressed(p.c.route.view !== "model" && item.layer === l)}
                              onClick={() => choose(item.layer)}
                            >
                              <b class="font-mono text-[13px] font-semibold">{label(item.layer)}</b>
                              <span>
                                {item.layer.ple ? "PLE / " : item.layer.memory ? "Engram / " : ""}
                                {item.layer.attention} / {item.layer.experts ? moeName(m) : "Dense"}
                              </span>
                              {item.secondary && <small class="ml-auto text-[11px]">{item.secondary}</small>}
                            </button>
                          )}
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
