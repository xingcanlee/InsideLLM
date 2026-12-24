import { residualName } from "../domain/model"
import { Popover } from "@kobalte/core/popover"
import { createMemo, createSignal, For, Show } from "solid-js"
import { models, type Controller } from "../controller"
import { nameOf, pressed, type Model } from "../domain/model"
import { Icon } from "../visuals"
import { cn, trigger } from "./styles"

const families: Record<string, string> = {
  "deepseek-ai": "DeepSeek",
  "zai-org": "GLM",
  MiniMaxAI: "MiniMax",
  moonshotai: "Kimi",
  tencent: "HY",
}
function describe(m: Model) {
  const org = m.name.split("/")[0],
    family = families[org] ?? org
  const kinds = [...new Set(m.layers.map((l) => l.attention))]

  const features = [
    m.layers.some((l) => l.experts) ? "MoE" : "",
    m.layers.some((l) => !l.experts) ? "Dense" : "",
    m.layers.some((l) => l.ple) ? "PLE" : "",
    m.layers.some((l) => l.selection !== null && l.selection !== l.index && l.attention === "DSA")
      ? "IndexShare"
      : "",
    m.layers.some((l) => l.hash) ? "Hash" : "",
    m.kvRank ? "MLA" : "",
    m.memory ? "Engram" : "",
    m.spark ? "DSpark" : "",
    residualName(m),
    m.loop ? "Loop SWA" : "",
    org === "tencent" ? "混元 腾讯 hunyuan tencent" : "",
    m.hy4?.flash ? "LatentMoE IndexPool" : "",
    m.kimi ? "LatentMoE SiTU NoPE" : "",
  ]
  return {
    m,
    family,
    label: nameOf(m),
    kind: m.loop ? "DSA / Loop" : features.includes("IndexShare") ? "DSA / IndexShare" : kinds.join(" / "),
    text: [m.id, family, nameOf(m), ...kinds, ...features].join(" ").toLowerCase(),
  }
}
const collator = new Intl.Collator("en", { numeric: true })
const entries = models.map(describe)
const groups = [...new Set(entries.map((e) => e.family))]
const sorted = groups.flatMap((family) =>
  entries.filter((e) => e.family === family).sort((a, b) => collator.compare(b.label, a.label)),
)
export function ModelPicker(p: { c: Controller }) {
  const [open, setOpen] = createSignal(false)
  const [query, setQuery] = createSignal("")
  const [family, setFamily] = createSignal("")
  const [cursor, setCursor] = createSignal(0)
  let input!: HTMLInputElement, list!: HTMLDivElement
  const results = createMemo(() => {
    const terms = query().toLowerCase().trim().split(/\s+/)
    return sorted.filter(
      (e) => (!family() || family() === e.family) && terms.every((t) => e.text.includes(t)),
    )
  })
  const current = () => results()[cursor()]
  function reset(text: string, group: string) {
    setQuery(text)
    setFamily(group)
    setCursor(0)
    list.scrollTop = 0
  }
  function show(state: boolean) {
    setOpen(state)
    if (state) {
      setFamily("")
      setQuery("")
      setCursor(sorted.findIndex((e) => e.m.id === p.c.route.model))
    }
  }
  function reveal() {
    list?.querySelector('[data-choice="' + current()?.m.id + '"]')?.scrollIntoView({ block: "nearest" })
  }
  function select(m: Model) {
    setOpen(false)
    if (m.id !== p.c.route.model) p.c.overview(m)
  }
  return (
    <div class="modelMenu ml-5 min-w-0 max-sm:ml-0 max-sm:flex-1">
      <Popover open={open()} onOpenChange={show} placement="bottom-start" gutter={6}>
        <Popover.Trigger
          aria-label="选择模型"
          class={cn(trigger, "modelName max-sm:gap-1 max-sm:px-1.5 max-sm:text-xs sm:min-w-[245px]")}
        >
          <span class="truncate">{nameOf(p.c.model())}</span>
          <Icon name="next" />
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            aria-label="选择模型"
            class="choicePopup modelPopup z-50 flex max-h-[min(640px,80dvh)] w-[min(430px,100vw-20px)] flex-col rounded-xl border border-line bg-white text-sm text-ink shadow-xl outline-none"
            onOpenAutoFocus={(e) => {
              e.preventDefault()
              input.focus({ preventScroll: true })
              requestAnimationFrame(reveal)
            }}
          >
            <div class="border-b border-line px-3 pt-2 pb-2.5">
              <label class="flex items-center gap-2 px-1 text-soft">
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 20 20"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="1.6"
                  aria-hidden="true"
                >
                  <circle cx="8.5" cy="8.5" r="6" />
                  <path d="M13 13l5 5" />
                </svg>
                <input
                  ref={input}
                  role="combobox"
                  aria-label="搜索模型或机制"
                  aria-controls="models"
                  aria-expanded="true"
                  aria-autocomplete="list"
                  aria-activedescendant={current() ? "option-" + current()!.m.id : undefined}
                  class="h-9 min-w-0 flex-1 text-ink outline-none placeholder:text-soft"
                  placeholder="搜索模型或机制"
                  value={query()}
                  onInput={(e) => reset(e.currentTarget.value, family())}
                  onKeyDown={(e) => {
                    if (e.isComposing || !results().length) return
                    if (e.key === "Enter") {
                      e.preventDefault()
                      select(current()!.m)
                    }
                    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                      e.preventDefault()
                      setCursor(
                        (i) => (i + results().length + (e.key === "ArrowDown" ? 1 : -1)) % results().length,
                      )
                      reveal()
                    }
                  }}
                />
                <span class="text-xs tabular-nums" aria-live="polite">
                  {results().length} 个
                </span>
              </label>
              <div class="mt-1 flex gap-0.5 rounded-lg bg-slate-100 p-0.5">
                {["", ...groups].map((f) => (
                  <button
                    class="flex-1 rounded-md px-1 py-1.5 text-xs font-medium text-body hover:text-primary aria-pressed:bg-white aria-pressed:text-primary aria-pressed:shadow-xs max-xs:text-[11px]"
                    aria-pressed={pressed(family() === f)}
                    onClick={() => {
                      reset(query(), f)
                      input.focus()
                    }}
                  >
                    {f || "全部"}
                  </button>
                ))}
              </div>
            </div>
            <div
              id="models"
              ref={list}
              role="listbox"
              aria-label="模型"
              class="scroll-surface min-h-36 scroll-stable overflow-y-auto overscroll-contain p-1.5"
            >
              <For each={results()} fallback={<p class="pt-12 text-center text-soft">未找到匹配模型</p>}>
                {(e, i) => (
                  <>
                    <Show when={!family() && results()[i() - 1]?.family !== e.family}>
                      <div role="presentation" class="px-2 pt-2 pb-1 text-xs font-semibold text-soft">
                        {e.family}
                      </div>
                    </Show>
                    <div
                      id={"option-" + e.m.id}
                      role="option"
                      data-choice={e.m.id}
                      aria-selected={pressed(p.c.route.model === e.m.id)}
                      data-active={i() === cursor() ? "yes" : undefined}
                      class="choiceItem grid min-h-10 cursor-pointer grid-cols-[minmax(0,1fr)_auto_52px] items-center gap-3 rounded-lg px-2 font-medium hover:bg-slate-100 aria-selected:bg-blue-50 aria-selected:text-primary data-[active=yes]:ring-1 data-[active=yes]:ring-blue-300 data-[active=yes]:ring-inset max-sm:gap-1 max-sm:text-xs"
                      onClick={() => select(e.m)}
                    >
                      <span class="break-words">{e.label}</span>
                      <span class="text-xs font-normal text-soft max-[365px]:hidden">{e.kind}</span>
                      <span class="text-right text-xs font-normal text-soft tabular-nums">
                        {e.m.layers.length} 层
                      </span>
                    </div>
                  </>
                )}
              </For>
            </div>
          </Popover.Content>
        </Popover.Portal>
      </Popover>
    </div>
  )
}
