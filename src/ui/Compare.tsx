import { Popover } from "@kobalte/core/popover"
import { createEffect, createMemo, createSignal, For, Show, untrack } from "solid-js"
import type { Controller } from "../controller"
import { entryById, filterModels, contextLabel, type Entry } from "../domain/catalog"
import { compareHref, comparisonModules, type Comparison, type modules } from "../domain/compareRoute"
import { hf, inLoop, pressed } from "../domain/model"
import { comparisonTargets } from "../domain/compareLayers"
import { compareColumns, specifications, layerFacts } from "../domain/comparison"
import { operatorColumn } from "../domain/operatorColumn"
import { parameters } from "../domain/parameters"
import { Icon } from "../visuals"
import { createCatalogFilters } from "./catalogFilters"
import { FamilyFilter } from "./FamilyFilter"
import { Disclosure } from "./Disclosure"
import { ChoiceMenu } from "./ChoiceMenu"
import { cn, badge, button, inputStyle, panel, primaryButton, segmented, segmentedItem, wrap } from "./styles"
import { accentColor, isSpecialResidual, layerStripColor } from "./tokens"
import "./compare.css"

import { Rows, SourcePath } from "./CompareRows"
import { OperatorDiff, OperatorLinks } from "./OperatorDiff"
const initial: Comparison = { items: [], mode: "matrix", explicitLayers: false, diff: false, step: "attn" }
type Props = { state: Comparison; entries: Entry[]; update: (patch: Partial<Comparison>) => void }

const presets = [
  { label: "GLM 版本演进", ids: ["glm51", "glm52", "glm53", "glm54"] },
  { label: "长上下文架构", ids: ["dsv41", "kimi-k31-pro", "glm54", "hy41-flash"] },
  { label: "Qwen 27B", ids: ["qwen35-27b", "qwen36-27b", "qwen38-27b"] },
]

function MatrixSelection(p: { entries: Entry[]; remove: (id: string) => void }) {
  const [open, setOpen] = createSignal(false)
  const count = () => (
    <span aria-live="polite" class="text-caption font-medium whitespace-nowrap tabular-nums">
      已选 <b class="font-semibold text-ink">{p.entries.length}</b> / 4
    </span>
  )
  const items = () => (
    <For each={p.entries}>
      {(entry, i) => (
        <button
          type="button"
          onClick={() => {
            if (p.entries.length === 1) setOpen(false)
            p.remove(entry.m.id)
          }}
          class={cn(
            button,
            "shrink-0 justify-start gap-1 px-2 py-1 text-ink max-sm:min-h-10 max-sm:border-transparent",
          )}
          aria-label={"移除 " + entry.label}
        >
          {i() === 0 && <Icon name="pin" />}
          <span class="min-w-0 flex-1 text-left max-sm:wrap-anywhere">{entry.label}</span>
          <Icon name="close" />
        </button>
      )}
    </For>
  )
  return (
    <>
      <div class="flex min-w-0 items-center gap-2 text-soft max-sm:hidden">
        {count()}
        <div class="flex min-w-0 gap-1.5 overflow-x-auto whitespace-nowrap empty:hidden">{items()}</div>
      </div>
      <Popover open={open()} onOpenChange={setOpen} placement="bottom-start" gutter={6}>
        <Popover.Trigger
          class="inline-flex min-h-8 items-center gap-1 text-primary disabled:text-soft sm:hidden"
          disabled={!p.entries.length}
        >
          {count()}
          <Icon name="chevronDown" />
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            aria-label="已选模型"
            class="choicePopup z-50 grid max-h-[60dvh] w-[min(320px,92vw)] overflow-y-auto rounded-lg border border-line bg-paper p-1.5 shadow-lg"
          >
            {items()}
          </Popover.Content>
        </Popover.Portal>
      </Popover>
    </>
  )
}

export function Compare(p: { c: Controller }) {
  const state = () => p.c.route.comparison ?? initial
  const entries = createMemo(() => state().items.map((i) => entryById.get(i.id)!))
  const edit = (patch: Partial<Comparison>) =>
    p.c.compare({ ...state(), ...patch }, !!patch.mode && patch.mode !== state().mode)
  const matrix = () => state().mode === "matrix"
  const singleSpec = () => !matrix() && entries().length === 1 && state().mode === "specs"
  function toggle(id: string) {
    const items = state().items
    edit({
      items: items.some((v) => v.id === id) ? items.filter((v) => v.id !== id) : [...items, { id, layer: 0 }],
    })
  }
  const { filters, update, reset } = createCatalogFilters("matrix")
  return (
    <main class={cn(wrap, "comparison pb-8")}>
      <div class="flex flex-wrap items-center justify-between gap-3 py-4 max-sm:py-3">
        <div class="flex min-w-0 flex-wrap items-baseline gap-2.5">
          <h1 class="text-display font-bold tracking-tight text-ink max-sm:text-heading">
            {matrix() ? "模型架构矩阵" : singleSpec() ? entries()[0].label : "架构对比"}
          </h1>
          <Show when={singleSpec()}>
            <span class={badge}>模型规格</span>
          </Show>
          <Show when={!matrix() && !singleSpec()}>
            <span class="text-caption font-medium text-soft">已选 {entries().length} 个模型</span>
          </Show>
        </div>
        <Show
          when={matrix()}
          fallback={
            <Show
              when={singleSpec()}
              fallback={
                <div class="flex flex-wrap items-center gap-2">
                  <button class={button} onClick={() => edit({ mode: "matrix" })}>
                    <Icon name="back" />
                    调整模型
                  </button>
                  <div class={segmented}>
                    {(["specs", "layers"] as const).map((mode) => (
                      <button
                        class={cn(segmentedItem, "px-3 py-1.5")}
                        aria-pressed={pressed(state().mode === mode)}
                        onClick={() => edit({ mode })}
                      >
                        {mode === "specs" ? "规格对比" : "层与算子"}
                      </button>
                    ))}
                  </div>
                </div>
              }
            >
              <div class="flex flex-wrap items-center gap-2">
                <button class={button} onClick={() => edit({ mode: "layers" })}>
                  层与算子
                </button>
                <button class={primaryButton} onClick={() => edit({ mode: "matrix" })}>
                  加入对比
                  <Icon name="arrow" />
                </button>
              </div>
            </Show>
          }
        >
          <div class="flex items-center gap-1.5 text-caption text-soft max-sm:w-full max-sm:overflow-x-auto max-sm:whitespace-nowrap max-sm:[&_button]:shrink-0">
            <span class="mr-0.5 max-sm:hidden">快速对比</span>
            {presets
              .filter((v) => v.ids.every((id) => entryById.has(id)))
              .map((v) => (
                <button
                  class="inline-flex items-center gap-1 rounded-md border border-line bg-paper px-2.5 py-1 text-caption font-medium text-body hover:border-line-strong hover:bg-surface-hover hover:text-ink"
                  onClick={() =>
                    edit({ ...initial, items: v.ids.map((id) => ({ id, layer: 0 })), mode: "specs" })
                  }
                >
                  {v.label}
                  <span class="text-faint" aria-hidden="true">
                    →
                  </span>
                </button>
              ))}
          </div>
        </Show>
      </div>
      <Show
        when={matrix()}
        fallback={
          <Show
            when={singleSpec()}
            fallback={<Detail c={p.c} state={state()} entries={entries()} update={edit} />}
          >
            <SingleSpecs entry={entries()[0]} />
          </Show>
        }
      >
        <div class={cn(panel, "overflow-hidden")}>
          <div class="flex flex-wrap items-center gap-2.5 border-b border-line bg-paper p-3">
            <div class="relative min-w-0 flex-1 basis-48 max-sm:basis-32 sm:max-w-72">
              <span class="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-soft">
                <Icon name="search" />
              </span>
              <input
                type="search"
                value={filters().query}
                aria-label="搜索矩阵"
                placeholder="搜索模型、机制或格式"
                class={cn(inputStyle, "w-full pl-8")}
                onInput={(ev) => update({ query: ev.currentTarget.value })}
              />
            </div>
            <FamilyFilter
              variant="matrix"
              value={filters().family}
              onSelect={(family) => update({ family })}
            />
            <ChoiceMenu
              label="矩阵排序"
              value={filters().sort}
              onSelect={(sort) => update({ sort })}
              class="ml-auto shrink-0"
              triggerClass="h-[34px] min-w-[126px] text-caption max-sm:min-w-[108px]"
              popupClass="w-[144px]"
              choices={[
                { id: "default", label: "按系列" },
                { id: "layers", label: "层数从多到少" },
                { id: "context", label: "上下文从长到短" },
                { id: "dim", label: "维度从大到小" },
              ]}
            />
          </div>
          <div class="flex flex-wrap items-center gap-2 border-b border-line bg-surface-subtle px-3.5 py-2.5">
            <MatrixSelection entries={entries()} remove={toggle} />
            <button
              class="ml-auto text-caption font-medium text-soft enabled:hover:text-ink"
              disabled={!entries().length}
              onClick={() => edit({ ...initial })}
            >
              清空
            </button>
            <button
              class={primaryButton}
              disabled={!entries().length}
              onClick={() => edit({ mode: "specs" })}
            >
              {entries().length === 1 ? "查看规格" : "开始对比"}
              <Icon name="arrow" />
            </button>
          </div>
          <Matrix
            selected={state().items.map((v) => v.id)}
            toggle={toggle}
            query={filters().query}
            family={filters().family}
            sort={filters().sort}
            reset={reset}
          />
        </div>
      </Show>
    </main>
  )
}

function SingleSpecs(p: { entry: Entry }) {
  const [sources, setSources] = createSignal(false)
  const e = () => p.entry
  const m = () => e().m
  const columns = createMemo(() => {
    const groups = compareColumns([specifications(e())])
    const left: typeof groups = []
    const right: typeof groups = []
    let leftRows = 0
    let rightRows = 0
    for (const g of groups) {
      if (leftRows <= rightRows) {
        left.push(g)
        leftRows += g.rows.length + 2
      } else {
        right.push(g)
        rightRows += g.rows.length + 2
      }
    }
    return [left, right]
  })
  return (
    <div class="space-y-4">
      <div class={cn(panel, "overflow-hidden")}>
        <div class="flex flex-wrap items-center justify-between gap-3 border-b border-line bg-surface-subtle px-4 py-2.5 text-caption text-soft">
          <div class="flex flex-wrap items-center gap-2">
            <span class="font-semibold text-ink">文本主干</span>
            <span class="text-line-strong" aria-hidden="true">
              ·
            </span>
            <span>
              {m().layers.length} 物理层{m().loop && " · 等效 " + e().executions + " 层"}
            </span>
            <span class="text-line-strong" aria-hidden="true">
              ·
            </span>
            <span>d = {m().dim.toLocaleString("en-US")}</span>
            <span class="text-line-strong" aria-hidden="true">
              ·
            </span>
            <span>{contextLabel(m().context)} 上下文</span>
          </div>
          <div class="flex items-center gap-4">
            <label class="text-caption font-medium text-body">
              <input
                type="checkbox"
                class="toggleSwitch"
                checked={sources()}
                onChange={(ev) => setSources(ev.currentTarget.checked)}
              />
              配置字段
            </label>
            <a
              href={"#/" + m().id}
              class="font-medium text-primary underline-offset-3 hover:underline max-sm:hidden"
            >
              查看全景 ↗
            </a>
          </div>
        </div>
        <div class="grid grid-cols-1 gap-5 px-5 py-4 md:grid-cols-[minmax(0,1fr)_auto] md:items-center">
          <div class="min-w-0">
            <div class="mb-2 text-caption font-semibold text-soft">层序分布</div>
            <LayerStrip e={e()} />
          </div>
          <div class="border-t border-line-subtle pt-3 text-caption md:min-w-[190px] md:border-t-0 md:border-l md:pt-0 md:pl-5">
            <div class="mb-1 font-semibold text-soft">锁定配置</div>
            <Show when={hf(m())} fallback={<span class="font-medium text-ink">本地归档</span>}>
              {(url) => (
                <a
                  href={url() + "config.json"}
                  target="_blank"
                  rel="noreferrer"
                  class="font-medium text-primary underline-offset-3 hover:underline"
                >
                  config.json ↗
                </a>
              )}
            </Show>
            <small class="mt-1 block font-mono text-caption text-faint" title={m().sha256}>
              SHA-256 · {m().sha256.slice(0, 12)}
            </small>
          </div>
        </div>
      </div>

      <div class="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
        <For each={columns()}>
          {(col) => (
            <div class="space-y-4">
              <For each={col}>
                {(g) => (
                  <section class={cn(panel, "overflow-hidden")}>
                    <h2 class="px-5 pt-4 pb-2 text-caption font-semibold tracking-[0.02em] text-soft">
                      {g.group}
                    </h2>
                    <div class="divide-y divide-line-subtle/75">
                      <For each={g.rows}>
                        {(row) => {
                          const cell = row.cells[0]
                          return (
                            <div
                              data-field={row.name}
                              title={cell.hint}
                              class="flex items-start justify-between gap-4 px-5 py-2.5 text-ui transition-colors hover:bg-surface-hover/55"
                            >
                              <div class="min-w-0 text-soft">
                                <span>{row.name}</span>
                                {sources() && cell.source && (
                                  <SourcePath
                                    path={cell.source}
                                    class="mt-0.5 block font-mono text-caption [overflow-wrap:break-word] text-faint"
                                  />
                                )}
                              </div>
                              <div class="min-w-0 text-right font-medium text-ink">
                                <Show when={cell.href} fallback={<span>{cell.text}</span>}>
                                  {(href) => (
                                    <a
                                      href={href()}
                                      class="font-medium text-primary underline-offset-3 hover:underline"
                                    >
                                      {cell.text} ↗
                                    </a>
                                  )}
                                </Show>
                                {cell.note && (
                                  <span class="ml-1.5 text-caption font-normal text-soft">{cell.note}</span>
                                )}
                              </div>
                            </div>
                          )
                        }}
                      </For>
                    </div>
                  </section>
                )}
              </For>
            </div>
          )}
        </For>
      </div>

      <div class={cn(panel, "px-4 py-3")}>
        <Breakdown e={e()} />
      </div>
      <p class="px-1 text-caption leading-5 text-soft">
        —
        表示该结构不适用或未建模。未声明表示配置未提供可识别的字段。上下文取配置上限。参数按文本主干主要矩阵估算，含记忆表，不含视觉编码器和
        Draft 分支，B 表示十亿。
      </p>
    </div>
  )
}

function Matrix(p: {
  selected: string[]
  toggle: (id: string) => void
  query: string
  family: string
  sort: string
  reset: () => void
}) {
  const results = createMemo(() => {
    const items = filterModels(p.query, p.family)
    const score = (e: Entry) =>
      p.sort === "layers" ? e.m.layers.length : p.sort === "context" ? e.m.context : e.m.dim
    return p.sort === "default" ? items : items.sort((a, b) => score(b) - score(a))
  })
  return (
    <div class="compareScroll matrixScroll scroll-surface" tabindex="0" aria-label="滚动查看模型">
      <table aria-label="全部模型架构矩阵" class="matrixTable">
        <thead>
          <tr>
            {[
              ["模型 · " + results().length, false],
              ["层数", true],
              ["维度 d", true],
              ["上下文", true],
              ["注意力", false],
              ["前馈", false],
              ["残差", false],
              ["关键机制", false],
              ["量化", false],
            ].map(([t, numeric]) => (
              <th scope="col" class={numeric ? "numCol" : undefined}>
                {t}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <For
            each={results()}
            fallback={
              <tr>
                <td colspan="9" class="py-10 text-soft">
                  <span class="sticky left-3.5 inline-block">
                    没有匹配的模型{" "}
                    <button class={cn(button, "ml-2")} onClick={p.reset}>
                      清除筛选
                    </button>
                  </span>
                </td>
              </tr>
            }
          >
            {(e) => {
              const m = e.m
              const selected = () => p.selected.includes(m.id)
              const disabled = () => !selected() && p.selected.length >= 4
              return (
                <tr
                  data-selected={selected() ? "yes" : undefined}
                  class={disabled() ? undefined : "cursor-pointer"}
                  onClick={(ev) => {
                    if (disabled()) return
                    if ((ev.target as HTMLElement).closest("a, input, button, label")) return
                    p.toggle(m.id)
                  }}
                >
                  <th scope="row">
                    <div class="flex items-center gap-2.5 max-sm:gap-2">
                      <input
                        type="checkbox"
                        class="matrixCheck"
                        checked={selected()}
                        disabled={disabled()}
                        onChange={() => p.toggle(m.id)}
                        aria-label={"选择 " + e.label}
                        data-model={m.id}
                      />
                      <a href={"#/" + m.id} title={"查看全景 · " + e.label}>
                        {/* Firefox can keep a hyphen and following digits on the same line. */}
                        <For each={e.label.split(/(?<=-)(?=\d)/)}>
                          {(part, i) => (
                            <>
                              {i() > 0 && <wbr />}
                              {part}
                            </>
                          )}
                        </For>
                      </a>
                    </div>
                  </th>
                  <td class="numCol font-mono whitespace-nowrap tabular-nums">
                    {m.layers.length}
                    {m.loop && (
                      <small class="block font-sans text-caption font-medium text-soft">
                        等效 {e.executions} 层
                      </small>
                    )}
                  </td>
                  <td class="numCol font-mono whitespace-nowrap tabular-nums">
                    {m.dim.toLocaleString("en-US")}
                  </td>
                  <td
                    class="numCol font-mono whitespace-nowrap tabular-nums"
                    title={m.context.toLocaleString("en-US") + " tokens"}
                  >
                    {contextLabel(m.context)}
                  </td>
                  <td>
                    <div class="flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
                      {e.kinds.map((k) => (
                        <span class="inline-flex items-center gap-1.5 text-caption font-medium text-ink">
                          <span
                            class="size-1.5 shrink-0 rounded-full"
                            style={{ background: accentColor(k) }}
                            aria-hidden="true"
                          />
                          {k}
                        </span>
                      ))}
                    </div>
                  </td>
                  <td>{e.feed}</td>
                  <td class="whitespace-nowrap">
                    {isSpecialResidual(e.residual) ? (
                      <span class="inline-flex items-center gap-1.5 text-caption font-medium text-ink">
                        <span
                          class="size-1.5 shrink-0 rounded-full"
                          style={{ background: accentColor(e.residual) }}
                          aria-hidden="true"
                        />
                        {e.residual}
                      </span>
                    ) : (
                      <span class="text-soft">{e.residual}</span>
                    )}
                  </td>
                  <td>{e.mechanisms.join(" · ") || "—"}</td>
                  <td class="whitespace-nowrap">{e.quant || <span class="text-soft">未声明</span>}</td>
                </tr>
              )
            }}
          </For>
        </tbody>
      </table>
    </div>
  )
}

function Detail(p: Props & { c: Controller }) {
  let scrollEl: HTMLDivElement | undefined
  const [sources, setSources] = createSignal(false)
  createEffect(
    () => [compareHref(p.state), p.c.comparisonOrigin()] as const,
    ([hash, origin]) => {
      if (!origin || origin.hash !== hash) return
      setSources(origin.sources)
      const frame = requestAnimationFrame(() => scrollEl?.scrollTo(origin.left, origin.top))
      return () => cancelAnimationFrame(frame)
    },
  )
  const layers = () => p.state.mode === "layers"
  const current = (i: number) => p.state.items[i]?.layer ?? 0
  const targets = createMemo(() => (layers() ? comparisonTargets(p.entries.map((e) => e.m)) : []))
  const moduleChoices = createMemo(() =>
    comparisonModules(p.entries.map((e) => e.m)).map(([id, label]) => ({ id, label })),
  )
  const choices = createMemo(() => {
    const points = targets().map((t) => ({
      ...t,
      id: t.step + "-" + t.layer,
      label: "L" + t.layer,
      detail: t.label,
    }))
    const active = points.find(
      (t) => t.step === p.state.step && p.state.items.every((v) => v.layer === t.layer),
    )
    return {
      value: active?.id ?? "custom",
      options: active ? points : [{ id: "custom", label: "自选层" }, ...points],
      points,
    }
  })
  function align(id: string) {
    const target = choices().points.find((t) => t.id === id)
    if (!target) return
    p.update({ items: p.state.items.map((v) => ({ id: v.id, layer: target.layer })), step: target.step })
    requestAnimationFrame(revealLayer)
  }
  createEffect(layers, (active) => {
    // Only auto-align on entry. Clearing a restored scroll position must not realign the table.
    if (!active || untrack(p.c.comparisonOrigin)) return
    const frame = requestAnimationFrame(revealLayer)
    return () => cancelAnimationFrame(frame)
  })
  function revealLayer() {
    if (!scrollEl) return
    const row = p.state.step === "ffn" ? "前馈" : p.state.step === "memory" ? "记忆" : ""
    const section = row ? scrollEl.querySelector(`[data-field="${row}"]`) : null
    const header = scrollEl.querySelector("thead th")
    const top =
      section && header
        ? scrollEl.scrollTop + section.getBoundingClientRect().top - header.getBoundingClientRect().bottom
        : 0
    // A narrow viewport can hide the only changed model (e.g. GLM-5.4).
    const changed = section?.querySelector(".changed") ?? scrollEl.querySelector(".changed")
    const left = changed
      ? scrollEl.scrollLeft +
        changed.getBoundingClientRect().right -
        scrollEl.getBoundingClientRect().left -
        scrollEl.clientWidth
      : 0
    scrollEl.scrollTo(Math.max(0, Math.ceil(left)), Math.max(0, top))
  }
  const columns = createMemo(() =>
    p.entries.map((e, i) => (layers() ? layerFacts(e, e.m.layers[current(i)]) : specifications(e))),
  )
  const shown = createMemo(() => compareColumns(columns()).flatMap((g) => g.rows))
  const count = () => shown().filter((r) => r.different).length
  const hasSources = () =>
    shown().some((r) => (!p.state.diff || r.different) && r.cells.some((c) => c.source))
  const opColumns = createMemo(() =>
    layers() ? p.entries.map((e, i) => operatorColumn(e, current(i), p.state.step)) : [],
  )
  const operators = createMemo(() => compareColumns(opColumns()).flatMap((g) => g.rows))
  const opCount = () => operators().filter((r) => r.different).length
  function showOperators() {
    if (!scrollEl) return
    const target = scrollEl.querySelector<HTMLElement>("[data-operator-group]")
    const header = scrollEl.querySelector("thead th")
    if (target && header) {
      scrollEl.scrollTop += target.getBoundingClientRect().top - header.getBoundingClientRect().bottom
      target.focus({ preventScroll: true })
    }
  }
  // Sticky headers can cover the next keyboard target even after native
  // scrolling. Reveal just that control, keeping the other axis in place.
  function revealFocused(target: EventTarget | null) {
    if (!(target instanceof HTMLElement) || !target.matches(":focus-visible") || !target.closest("td,th"))
      return
    requestAnimationFrame(() => {
      if (!scrollEl || document.activeElement !== target) return
      const origin = scrollEl.getBoundingClientRect()
      const fixed = scrollEl.querySelector("thead th")!.getBoundingClientRect()
      const item = target.getBoundingClientRect()
      const right = origin.left + scrollEl.clientWidth - 4
      const bottom = origin.top + scrollEl.clientHeight - 4
      if (item.left < fixed.right + 4) scrollEl.scrollLeft += item.left - fixed.right - 4
      else if (item.right > right) scrollEl.scrollLeft += item.right - right
      if (target.closest("thead")) return
      if (item.top < fixed.bottom + 4) scrollEl.scrollTop += item.top - fixed.bottom - 4
      else if (item.bottom > bottom) scrollEl.scrollTop += item.bottom - bottom
    })
  }
  function base(id: string) {
    const items = p.state.items
    p.update({ items: [items.find((v) => v.id === id)!, ...items.filter((v) => v.id !== id)] })
    requestAnimationFrame(() => {
      if (scrollEl) scrollEl.scrollLeft = 0
    })
  }
  function choose(id: string, layer: number) {
    p.update({ items: p.state.items.map((v) => (v.id === id ? { id, layer } : v)) })
  }
  return (
    <div class={cn(panel, "overflow-hidden")}>
      <div class="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line bg-paper px-4 py-2.5 text-caption text-soft max-sm:gap-2.5 max-sm:px-2.5">
        <Show when={p.entries.length > 1} fallback={<b class="font-semibold text-ink">文本主干</b>}>
          <span aria-live="polite" class="whitespace-nowrap">
            <Show
              when={layers()}
              fallback={
                <>
                  与基准相比，规格有 <b class="font-semibold text-ink">{count()}</b> 项差异
                </>
              }
            >
              所选层差异 · 结构 <b class="font-semibold text-ink">{count()}</b> · 算子{" "}
              <b class="font-semibold text-ink">{opCount()}</b>
            </Show>
          </span>
          <label class="font-medium text-body">
            <input
              type="checkbox"
              class="toggleSwitch"
              checked={p.state.diff}
              onChange={(ev) => p.update({ diff: ev.currentTarget.checked })}
            />
            仅看差异
          </label>
        </Show>
        <Show when={layers()}>
          <div class="ml-auto flex max-w-full flex-wrap items-center gap-2 max-sm:w-full max-sm:gap-1.5">
            <Show when={targets().length > 1}>
              <span class="font-medium text-soft max-sm:hidden">同步定位</span>
              <ChoiceMenu
                label="同步定位"
                value={choices().value}
                onSelect={align}
                class="inline-flex min-w-0 max-sm:flex-1"
                triggerClass="h-8 w-full text-caption max-sm:gap-1 max-sm:px-1.5 sm:w-44"
                popupClass="w-52"
                choices={choices().options}
              />
            </Show>
            <span class="ml-2 font-medium text-soft max-md:hidden">比较模块</span>
            <ChoiceMenu
              label="比较模块"
              value={p.state.step}
              onSelect={(id) => {
                p.update({ step: id as keyof typeof modules })
                requestAnimationFrame(showOperators)
              }}
              class="inline-flex"
              triggerClass="h-8 min-w-[104px] text-caption max-sm:min-w-20 max-sm:px-1.5"
              popupClass="w-[136px]"
              choices={moduleChoices()}
            />
            <button
              class="font-medium text-primary hover:underline"
              onClick={showOperators}
              aria-label="查看算子"
            >
              <span class="max-[360px]:hidden">查看</span>算子 ↓
            </button>
          </div>
        </Show>
        <Show when={!layers() && hasSources()}>
          <label class="font-medium text-body">
            <input
              type="checkbox"
              class="toggleSwitch"
              checked={sources()}
              onChange={(ev) => setSources(ev.currentTarget.checked)}
            />
            配置字段
          </label>
        </Show>
      </div>
      <div
        ref={scrollEl}
        onFocusIn={(e) => revealFocused(e.target)}
        onClick={(event) => {
          if (
            event.defaultPrevented ||
            event.button !== 0 ||
            event.ctrlKey ||
            event.metaKey ||
            event.shiftKey ||
            event.altKey
          )
            return
          const link =
            event.target instanceof Element && event.target.closest<HTMLAnchorElement>('a[href^="#/"]')
          if (!link || link.target) return
          const model = link.hash.split("/")[1]
          if (!p.state.items.some((item) => item.id === model)) return
          p.c.setComparisonOrigin({
            hash: compareHref(p.state),
            model,
            left: event.currentTarget.scrollLeft,
            top: event.currentTarget.scrollTop,
            sources: sources(),
          })
        }}
        class="compareScroll detailScroll scroll-surface"
        tabindex="0"
        aria-label="滚动查看架构差异"
      >
        <table
          aria-label="架构差异"
          class="compareTable"
          data-layers={layers() || undefined}
          style={{ "--models": p.entries.length }}
        >
          <thead>
            <tr>
              <th scope="col">
                {layers() ? "主干层" : "对比项"}
                <Show when={layers() && p.entries.length > 1}>
                  <span class="mt-1 hidden text-caption font-normal text-soft max-[521px]:block">
                    左右滑动
                  </span>
                </Show>
              </th>
              <For each={p.entries}>
                {(e, i) => (
                  <th scope="col" data-column={e.m.id}>
                    <div class="flex flex-wrap items-center justify-between gap-1.5">
                      <a href={"#/" + e.m.id}>{e.label} ↗</a>
                      {p.entries.length > 1 &&
                        (i() === 0 ? (
                          <span class="rounded-md border border-primary-border bg-primary-soft px-2 py-0.5 text-caption font-semibold text-primary">
                            基准
                          </span>
                        ) : (
                          <button
                            class={cn(button, "px-2 py-0.5 text-caption text-soft hover:text-ink")}
                            onClick={() => base(e.m.id)}
                          >
                            设为基准
                          </button>
                        ))}
                    </div>
                    <Show when={layers()}>
                      <ChoiceMenu
                        label={e.label + " 物理层"}
                        value={String(current(i()))}
                        onSelect={(id) => choose(e.m.id, Number(id))}
                        class="mt-2 w-full"
                        sameWidth
                        searchable={e.m.layers.length > 20}
                        triggerClass="h-auto w-full text-caption max-sm:gap-1 max-sm:px-1.5 [&>span]:text-left [&>span]:text-balance [&>span]:break-keep [&>span]:whitespace-normal"
                        choices={e.m.layers.map((l) => ({
                          id: String(l.index),
                          label: "L" + l.index,
                          detail:
                            l.attention +
                            " · " +
                            (l.experts ? "MoE" : "Dense") +
                            (inLoop(e.m, l) ? " · 循环" : "") +
                            (l.ple ? " · PLE" : l.memory ? " · Engram" : ""),
                        }))}
                      />
                    </Show>
                  </th>
                )}
              </For>
            </tr>
          </thead>
          <Show when={!layers() && !p.state.diff}>
            <tbody>
              <tr>
                <th scope="row">层序</th>
                <For each={p.entries}>
                  {(e) => (
                    <td>
                      <LayerStrip e={e} />
                    </td>
                  )}
                </For>
              </tr>
            </tbody>
          </Show>
          <Show when={count() === 0 && p.entries.length > 1}>
            <tbody>
              <tr>
                <td colspan={p.entries.length + 1} class="py-8 text-soft">
                  <span class="sticky left-3.5 inline-block max-w-[calc(100vw-72px)]">
                    当前{layers() ? "层结构" : "规格"}字段未发现差异。权重内容和训练方式未参与比较。
                  </span>
                </td>
              </tr>
            </tbody>
          </Show>
          <Rows columns={columns()} diff={p.state.diff} sources={sources()} />
          <Show
            when={layers()}
            fallback={
              <tbody>
                <tr>
                  <th scope="row" class="align-top">
                    <span class="inline-flex min-h-9 items-center pointer-coarse:min-h-10">估算口径</span>
                  </th>
                  <For each={p.entries}>
                    {(e) => (
                      <td class="align-top">
                        <Breakdown e={e} />
                      </td>
                    )}
                  </For>
                </tr>
                <tr>
                  <th scope="row">锁定配置</th>
                  <For each={p.entries}>
                    {(e) => (
                      <td>
                        <Show when={hf(e.m)} fallback={<span>本地归档</span>}>
                          {(url) => (
                            <a href={url() + "config.json"} target="_blank" rel="noreferrer">
                              config.json ↗
                            </a>
                          )}
                        </Show>
                        <small class="block font-mono text-caption text-faint" title={e.m.sha256}>
                          SHA-256 · {e.m.sha256.slice(0, 12)}
                        </small>
                      </td>
                    )}
                  </For>
                </tr>
              </tbody>
            }
          >
            <OperatorLinks
              entries={p.entries}
              state={p.state}
              onSelect={(id, layer) => {
                choose(id, layer)
                requestAnimationFrame(showOperators)
              }}
            />
            <OperatorDiff
              columns={opColumns()}
              diff={p.state.diff}
              count={operators().length}
              differences={opCount()}
            />
          </Show>
        </table>
      </div>
      <p class="border-t border-line bg-surface-subtle px-4 py-2.5 text-caption leading-5 text-soft">
        — 表示该结构不适用或未建模。
        {layers()
          ? "执行位置从 0 开始。按 Decode 逻辑节点 ID 对齐，比较输出维度、依赖和重复次数。未比较后端实现与实际运行性能。"
          : "未声明表示配置未提供可识别的字段。上下文取配置上限。参数按文本主干主要矩阵估算，含记忆表，不含视觉编码器和 Draft 分支，B 表示十亿。"}
      </p>
    </div>
  )
}

function LayerStrip(p: { e: Entry }) {
  const { m, kinds } = p.e
  return (
    <div class="py-1">
      <div class="flex h-2.5 gap-px overflow-hidden bg-surface-subtle" aria-hidden="true">
        {m.layers.map((l) => (
          <span class="flex-1" style={{ background: layerStripColor(l.attention) }} />
        ))}
      </div>
      <div class="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-caption">
        {kinds.map((k) => (
          <a
            href={"#/" + m.id + "/layer/" + m.layers.find((l) => l.attention === k)!.index + "/attn"}
            class="inline-flex items-center gap-1.5 font-medium text-body hover:text-primary"
          >
            <span class="size-2 border border-line" style={{ background: layerStripColor(k) }} />
            {k}
          </a>
        ))}
      </div>
    </div>
  )
}

function Breakdown(p: { e: Entry }) {
  const result = parameters(p.e.m)
  return (
    <Disclosure label="参数分项与计算范围" class="@container text-caption leading-5 text-soft">
      <p class="mb-2">{result.scope}</p>
      <Show when={result.parts.length > 0}>
        <div class="mb-1 hidden text-right @[18rem]:block">总量 / 每 Token 激活</div>
        {result.parts.map((v) => (
          <div class="flex flex-col gap-x-3 border-t border-line-subtle py-1.5 @[24rem]:flex-row @[24rem]:flex-wrap @[24rem]:justify-between">
            <span class="text-body">{v.label}</span>
            <div class="grid w-full grid-cols-[auto_1fr] gap-x-1 text-right @[18rem]:ml-auto @[18rem]:flex @[18rem]:w-auto">
              <span class="text-left @[18rem]:hidden">总量</span>
              <span class="font-mono text-ink">{v.total.toLocaleString("en-US")}</span>
              <span class="text-left @[18rem]:hidden">激活</span>
              <span class="hidden @[18rem]:inline">/</span>
              <span class="font-mono text-ink">{v.active.toLocaleString("en-US")}</span>
            </div>
          </div>
        ))}
      </Show>
    </Disclosure>
  )
}
