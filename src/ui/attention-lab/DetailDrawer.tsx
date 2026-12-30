import { useModal } from "../useModal"
import { ModuleLinks } from "../ModuleLinks"
import { href, initial } from "../../domain/navigation"
import { For, Show, createEffect, createMemo, createSignal, lazy } from "solid-js"
import type { LabLesson, LabState, SceneId } from "../../domain/attention-lab/scenes"
import { groupQueries } from "../../domain/mechanisms/attention"
import { implementations } from "../../domain/mechanisms/sources"
import { label, nameOf, pressed, type Layer, type Model, type Phase } from "../../domain/model"
import { graphFor } from "../../domain/graph"
import { stepsFor } from "../../domain/steps"
import { SourceGroups } from "../SourceCard"
import { Icon } from "../../visuals"
import { Facts } from "../Facts"
import { Disclosure } from "../Disclosure"
import { Formula } from "../Formula"
import { button, cn, dialogStyle, iconButton, paragraph } from "../styles"
import type { Dimensions } from "./flow/dimensions"
import { MemoryPanel } from "./MemoryPanel"
import { modulePath, type ArchSpec, type BuildStep } from "./flow/spec"

const Experiment = lazy(() => import("./Experiment"), { export: "Experiment" })

const tabs = [
  { id: "formula", label: "公式推演" },
  { id: "memory", label: "显存估算" },
  { id: "experiment", label: "数值实验" },
  { id: "sources", label: "源码" },
] as const
type Tab = (typeof tabs)[number]["id"]
const panelClass = "scroll-surface min-h-0 min-w-0 flex-1 overflow-y-auto overscroll-contain p-5 max-sm:p-3.5"

const SCENE_PAPERS: Record<SceneId, { label: string; url: string }> = {
  dense: { label: "Attention Is All You Need (arXiv:1706.03762)", url: "https://arxiv.org/abs/1706.03762" },
  rope: { label: "RoFormer / RoPE (arXiv:2104.09864)", url: "https://arxiv.org/abs/2104.09864" },
  heads: { label: "GQA (arXiv:2305.13245)", url: "https://arxiv.org/abs/2305.13245" },
  swa: { label: "Mistral SWA (arXiv:2310.06825)", url: "https://arxiv.org/abs/2310.06825" },
  mla: { label: "DeepSeek-V2 MLA (arXiv:2405.04434)", url: "https://arxiv.org/abs/2405.04434" },
  dsa: { label: "相关工作 · Native Sparse Attention", url: "https://arxiv.org/abs/2502.11089" },
  blocks: { label: "Native Sparse Attention (arXiv:2502.11089)", url: "https://arxiv.org/abs/2502.11089" },
  compression: {
    label: "相关工作 · Native Sparse Attention",
    url: "https://arxiv.org/abs/2502.11089",
  },
  csa2: { label: "相关工作 · arXiv:2405.12981", url: "https://arxiv.org/abs/2405.12981" },
  delta: { label: "Gated Delta Networks (arXiv:2412.06464)", url: "https://arxiv.org/abs/2412.06464" },
}

export function DetailDrawer(p: {
  lesson: LabLesson
  dims: Dimensions
  spec: ArchSpec
  docked: boolean
  captionVisible: boolean
  onStageChange: (stage: number) => void
  activeFlowStage: number
  queryNote?: string
  model: Model
  layer: Layer
  lab: LabState
  onChangeLab: (patch: Partial<LabState>) => void
  group: number
  bound: boolean
  phase: Phase
  pending: boolean
  onClose: () => void
  onOpenOperators: (opId: string) => void
}) {
  let dialog!: HTMLDialogElement
  let formulas!: HTMLElement
  let sourcesPanel!: HTMLElement
  let backdropPress = false

  function outside(e: MouseEvent) {
    const b = dialog.getBoundingClientRect()
    return (
      e.target === dialog &&
      (e.clientX < b.left || e.clientX >= b.right || e.clientY < b.top || e.clientY >= b.bottom)
    )
  }

  const [view, setView] = createSignal<Exclude<Tab, "experiment">>("formula")
  const [allSteps, setAllSteps] = createSignal(false)
  const [visitedExperiment, setVisitedExperiment] = createSignal(false)
  const tab = createMemo(() => (p.lab.experiment ? "experiment" : view()))
  const title = createMemo(() => (p.bound ? p.layer.attention : p.spec.title.split(" · ").at(-1)))
  function selectTab(next: Tab) {
    if (next === tab()) return
    if (next !== "experiment") setView(next)
    if (p.lab.experiment !== (next === "experiment")) p.onChangeLab({ experiment: next === "experiment" })
  }
  function tabKey(e: KeyboardEvent, index: number) {
    if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.isComposing) return
    const n = tabs.length
    const next = { ArrowLeft: (index + n - 1) % n, ArrowRight: (index + 1) % n, Home: 0, End: n - 1 }[e.key]
    if (next === undefined) return
    e.preventDefault()
    selectTab(tabs[next].id)
    dialog.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next].focus({ preventScroll: true })
  }
  function panel(id: Tab) {
    return { role: "tabpanel" as const, id: "lab-panel-" + id, "aria-labelledby": "lab-tab-" + id }
  }
  const activeStep = createMemo(() => p.spec.steps[p.activeFlowStage])
  // Preserve each tab's reading position unless the diagram changed behind it.
  let revealed: BuildStep | undefined
  function revealStep() {
    if (tab() !== "formula") return
    const step = formulas.querySelector<HTMLElement>('[aria-current="step"]')
    if (!step) return
    revealed = activeStep()
    const bounds = formulas.getBoundingClientRect()
    const row = step.getBoundingClientRect()
    if (row.top < bounds.top || row.height > bounds.height) formulas.scrollTop += row.top - bounds.top - 8
    else if (row.bottom > bounds.bottom) formulas.scrollTop += row.bottom - bounds.bottom + 8
  }

  useModal(
    () => dialog,
    revealStep,
    () => p.docked,
  )
  createEffect(
    () => [activeStep(), allSteps(), tab()] as const,
    ([step, expanded, panel], prev) => {
      if (step !== prev?.[0]) sourcesPanel.scrollTop = 0
      if (panel !== "formula" || (step === revealed && expanded === prev?.[1])) return
      const frame = requestAnimationFrame(revealStep)
      return () => cancelAnimationFrame(frame)
    },
  )
  createEffect(
    () => p.lab.experiment,
    (open) => {
      if (open) setVisitedExperiment(true)
    },
  )
  const paper = createMemo(() => SCENE_PAPERS[p.lesson.scene])

  const attnStep = createMemo(() => stepsFor(p.model, p.layer, p.phase).find((s) => s.id === "attn")!)
  const operators = createMemo(() => graphFor(p.model, p.layer, attnStep(), p.phase))
  const target = createMemo(() => {
    const step = activeStep()
    if (!step) return
    const source = step.sourceLayer === undefined ? undefined : p.model.layers[step.sourceLayer]
    const nodes = source
      ? graphFor(
          p.model,
          source,
          stepsFor(p.model, source, "decode").find((s) => s.id === "attn")!,
          "decode",
        )
      : operators()
    const op = step.opIds.find((id) => nodes.some((node) => node.id === id))
    if (!op) return
    return { op, source }
  })
  const branch = () => modulePath(p.model, p.layer, activeStep().id)
  const sourceLayer = () => target()?.source ?? p.layer
  const sources = createMemo(() => {
    const layer = sourceLayer()
    const step =
      layer === p.layer ? attnStep() : stepsFor(p.model, layer, "decode").find((s) => s.id === "attn")!
    return implementations(
      p.model,
      layer,
      step,
      layer === p.layer ? p.phase : "decode",
      branch(),
      target()?.op,
    )
  })
  const moduleRoute = createMemo(() => ({
    ...initial(p.model, p.layer, "decode", "attn", p.lab.contextLen - 1),
    path: branch(),
    group: p.group,
    sourceOp: target()?.source ? "" : (target()?.op ?? ""),
  }))

  const overlayChips = createMemo(() => {
    const ov = p.lesson.overlays
    const chips: { label: string; detail: string }[] = []
    if (ov.qkNorm !== "none") {
      chips.push({ label: "QK-Norm", detail: ov.qkNorm === "head" ? "按头 RMSNorm" : "按层 RMSNorm" })
    }
    if (ov.noPE) {
      chips.push({ label: "NoPE", detail: "无位置编码分支" })
    }
    if (ov.outputGate && operators().some((op) => op.id === "output-gate")) {
      chips.push({ label: "Output Gate", detail: "输出门控缩放" })
    }
    if (ov.sink) {
      chips.push({ label: "Attention Sink", detail: "可学习 Sink Bias" })
    }
    if (ov.groupedWo) chips.push({ label: "分组输出", detail: "分组低秩输出投影" })
    if (ov.inverseRope) {
      chips.push({ label: "Inv-RoPE", detail: "输出前执行 Inverse RoPE" })
    }
    if (ov.inLoop) {
      chips.push({ label: "Loop SWA", detail: "循环区第二轮局部滑窗" })
    }
    if (ov.indexPool) {
      chips.push({ label: "IndexPool", detail: "分组池化索引" })
    }
    if (ov.reuseKV !== null) {
      chips.push({ label: `复用 KV · L${ov.reuseKV}`, detail: "共享上游层 KV 缓存" })
    }
    if (ov.reuseIndex !== null) {
      chips.push({ label: `复用 Top-K · L${ov.reuseIndex}`, detail: "共享稀疏索引结果" })
    }
    if (ov.candidatePool !== null) {
      chips.push({ label: `候选池 · L${ov.candidatePool}`, detail: "块级候选池供 Reindex" })
    }
    return chips
  })

  const specRows = createMemo((): [string, string][] => [
    ["模型 / 层", `${nameOf(p.model)} · ${label(p.layer)}`],
    ["注意力机制", p.layer.attention],
    ["隐藏维度", String(p.model.dim)],
    ...(p.bound && p.layer.attention === "GQA"
      ? [["当前 KV 组", `${p.group} · ${groupQueries(p.model, p.group)}`] as [string, string]]
      : []),
    ...attnStep().rows,
  ])

  return (
    <dialog
      ref={dialog}
      aria-label="推演详情"
      data-docked={p.docked ? "true" : "false"}
      class={cn(
        dialogStyle,
        "m-0 min-h-0 flex-col open:flex",
        p.docked
          ? "static h-full max-h-none w-[clamp(510px,30vw,560px)] shrink-0 rounded-lg shadow-none"
          : "fixed inset-y-0 right-0 left-auto h-dvh max-h-dvh w-[min(520px,100vw)] max-w-none rounded-none border-y-0 border-r-0 max-sm:border-0",
      )}
      onPointerDown={(e) => {
        backdropPress = e.button === 0 && outside(e)
      }}
      onClick={(e) => {
        if (backdropPress && outside(e)) p.onClose()
        backdropPress = false
      }}
      onCancel={(e) => {
        e.preventDefault()
        p.onClose()
      }}
    >
      <header class="flex shrink-0 items-center gap-2 px-5 pt-3 pb-2 max-sm:px-3.5">
        <div class="min-w-0 flex-1">
          <h2 class="text-heading font-semibold">{title()} · 推演详情</h2>
          <p class="mt-1 text-caption wrap-anywhere text-soft">
            {p.bound ? nameOf(p.model) + " · " + label(p.layer) : "教学示例"}
            <Show when={p.spec.supportsPhase}> · {p.phase === "decode" ? "Decode" : "Prefill"}</Show>
          </p>
        </div>
        <Show when={p.pending}>
          <output class="text-caption text-primary">正在加载…</output>
        </Show>
        <button
          type="button"
          class={cn(iconButton, "self-start pointer-coarse:size-10")}
          aria-label="关闭详情抽屉"
          onClick={p.onClose}
        >
          <Icon name="close" />
        </button>
      </header>
      <div
        class="grid shrink-0 grid-cols-4 border-b border-line px-5 max-sm:px-2"
        role="tablist"
        aria-label="推演详情"
      >
        <For each={tabs}>
          {(item, index) => (
            <button
              type="button"
              role="tab"
              id={"lab-tab-" + item.id}
              aria-selected={pressed(tab() === item.id)}
              aria-controls={"lab-panel-" + item.id}
              tabindex={tab() === item.id ? 0 : -1}
              class="-mb-px min-h-11 border-b-2 border-transparent text-ui font-medium text-soft hover:text-ink focus-visible:-outline-offset-2 aria-selected:border-primary aria-selected:font-semibold aria-selected:text-primary max-sm:text-caption"
              onKeyDown={(event) => tabKey(event, index())}
              onClick={() => selectTab(item.id)}
            >
              {item.label}
            </button>
          )}
        </For>
      </div>

      <section ref={formulas} {...panel("formula")} class={panelClass} hidden={tab() !== "formula"}>
        <div class="mb-2 flex items-center justify-between gap-2">
          <h3 class="text-ui font-semibold">
            推演步骤{" "}
            <span class="ml-1 text-caption font-normal text-soft">
              {p.activeFlowStage + 1} / {p.spec.steps.length}
            </span>
          </h3>
          <button
            type="button"
            class="min-h-8 px-1 text-caption text-primary hover:underline"
            aria-pressed={pressed(allSteps())}
            onClick={() => setAllSteps(!allSteps())}
          >
            {allSteps() ? "只看当前步" : "展开全部"}
          </button>
        </div>
        <ol class="space-y-1">
          <For each={p.spec.steps}>
            {(fs, idx) => {
              const current = () => idx() === p.activeFlowStage
              return (
                <li
                  aria-current={current() ? "step" : undefined}
                  class={cn("rounded-md", current() && "bg-primary-soft")}
                >
                  <button
                    type="button"
                    class={cn(
                      "flex min-h-10 w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-ui focus-visible:-outline-offset-2 pointer-coarse:min-h-11",
                      current() ? "font-semibold text-primary" : "text-body hover:bg-surface-subtle",
                    )}
                    aria-pressed={pressed(current())}
                    onClick={() => p.onStageChange(idx())}
                  >
                    <span class="w-4 shrink-0 text-center font-mono text-caption">{idx() + 1}</span>
                    <span class="flex-1">{fs.label.replace(/^\d+\.\s*/, "")}</span>
                    <Show
                      when={current()}
                      fallback={
                        <Show when={!allSteps()}>
                          <span class="-rotate-90 text-soft">
                            <Icon name="chevronDown" />
                          </span>
                        </Show>
                      }
                    >
                      <span class="shrink-0 text-caption">当前</span>
                    </Show>
                  </button>
                  <Show when={current() || allSteps()}>
                    <div class="pr-3 pb-3 pl-9 max-sm:pl-3">
                      <div class="mb-1 scroll-surface overflow-x-auto overflow-y-hidden py-1.5 text-ink">
                        <Formula tex={fs.formulaTex} />
                      </div>
                      <Show when={!current() || !p.captionVisible}>
                        <p class="text-ui leading-relaxed text-body">{fs.caption}</p>
                      </Show>
                      <Show when={current()}>
                        <div class="mt-2">
                          <Show when={!p.captionVisible && p.queryNote}>
                            {(note) => <p class="mb-2 text-caption text-primary tabular-nums">{note()}</p>}
                          </Show>
                          <Show
                            when={target()}
                            fallback={<p class="text-caption text-soft">当前层未单独展开这一步的算子。</p>}
                          >
                            {(match) => (
                              <Show
                                when={match().source}
                                fallback={
                                  <button
                                    type="button"
                                    class={cn(button, "text-primary hover:border-primary-border")}
                                    onClick={() => p.onOpenOperators(match().op)}
                                  >
                                    <Icon name="graph" />
                                    <span>{p.bound ? "在算子图中查看" : "在参考模型算子图中查看"}</span>
                                  </button>
                                }
                              >
                                {(source) => (
                                  <a
                                    class={cn(button, "text-primary hover:border-primary-border")}
                                    href={href({
                                      ...initial(p.model, source(), "decode", "attn", p.lab.contextLen - 1),
                                      path: branch(),
                                      op: match().op,
                                    })}
                                  >
                                    <Icon name="graph" />
                                    查看来源 L{source().index} 的算子图
                                  </a>
                                )}
                              </Show>
                            )}
                          </Show>
                        </div>
                      </Show>
                    </div>
                  </Show>
                </li>
              )
            }}
          </For>
        </ol>
        <div class="mt-4 border-t border-line-subtle pt-2">
          <Disclosure label="张量维度对照" meta={p.bound ? "当前模型" : "教学示例"}>
            <p class="mb-3 text-caption leading-relaxed text-body">
              {p.lesson.scene === "rope"
                ? "图中按单头、单个位置标注。"
                : "分头后的轴依次为 [Batch, 头数, seq_len, head_dim]。Prefill 输入 N 个位置，Decode 每条序列输入 1 个位置。"}
              权重由整个批次共用。图中标注逻辑形状，色块仅作示意。实际实现可以合并 Token 或分页存储。
            </p>
            <dl class="grid grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-6 gap-y-1.5 text-caption max-sm:gap-x-4">
              <For each={p.dims.legend}>
                {(entry) => (
                  <>
                    <dt class="text-ink">
                      <Formula tex={`${entry[0][0]} = ${entry[0][1]}`} />
                    </dt>
                    <dd class="text-body">{entry[1]}</dd>
                  </>
                )}
              </For>
            </dl>
          </Disclosure>
          <Disclosure label="相关推导" meta={`${p.lesson.steps.length} 步`}>
            <p class="text-caption text-soft">以下为同类架构的通用推导，包含当前层可能未使用的分支。</p>
            <For each={p.lesson.steps}>
              {(step) => (
                <section class="mt-4">
                  <h4 class="text-ui font-semibold text-ink">{step.title}</h4>
                  <div class="my-2 scroll-surface overflow-x-auto py-2">
                    <Formula tex={step.formula} display />
                  </div>
                  <p class={paragraph}>{step.summary}</p>
                </section>
              )}
            </For>
          </Disclosure>

          <Disclosure
            label={p.bound ? "本层规格与特性" : "参考模型规格"}
            meta={p.bound ? label(p.layer) : nameOf(p.model) + " · " + label(p.layer)}
          >
            <Show when={overlayChips().length > 0}>
              <div class="mb-3 flex flex-wrap gap-x-3 gap-y-1 text-caption">
                <For each={overlayChips()}>
                  {(chip) => (
                    <span
                      title={chip.detail}
                      class="inline-flex items-center gap-1.5 font-medium text-primary"
                    >
                      <span class="size-1.5 rounded-full bg-primary" aria-hidden="true" />
                      {chip.label}
                    </span>
                  )}
                </For>
              </div>
            </Show>

            <Facts rows={specRows()} />
          </Disclosure>
        </div>
        <Show when={p.bound}>
          <div class="mt-3 flex flex-wrap items-center justify-between gap-2 text-caption">
            <span class="text-soft">本层详情 · 位置 {p.lab.contextLen - 1}</span>
            <ModuleLinks
              route={moduleRoute()}
              label={label(p.layer) + " " + p.layer.attention}
              class="gap-x-4 font-medium [&_a]:py-1"
            />
          </div>
        </Show>
      </section>
      <section {...panel("memory")} hidden={tab() !== "memory"} class={panelClass}>
        <MemoryPanel
          example={p.bound ? undefined : p.spec}
          lesson={p.lesson}
          contextLen={p.lab.contextLen}
          kvGroups={p.lab.kvGroups}
          onChangeContext={(contextLen) => p.onChangeLab({ contextLen })}
        />
      </section>
      <section {...panel("experiment")} hidden={tab() !== "experiment"} class={panelClass}>
        <Show when={p.lab.experiment || visitedExperiment()}>
          <Experiment state={p.lab} lesson={p.lesson} change={p.onChangeLab} />
        </Show>
      </section>
      <section ref={sourcesPanel} {...panel("sources")} hidden={tab() !== "sources"} class={panelClass}>
        <div class="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h3 class="text-ui font-semibold text-ink">{activeStep().label}</h3>
          <span data-source-layer={sourceLayer().index} class="text-caption text-soft">
            {target()?.source ? "来源层 " : ""}
            {label(sourceLayer())} · {sourceLayer().attention}
          </span>
        </div>

        <Show when={!p.bound}>
          <p class="mb-4 text-caption text-soft">
            参考模型为 {nameOf(p.model)} · {label(p.layer)}，维度和执行路径可能与教学示例不同。
          </p>
        </Show>
        <SourceGroups sources={sources()} />
        <div class="mt-3 flex flex-wrap items-center gap-2">
          <a
            href={paper().url}
            target="_blank"
            rel="noreferrer"
            class={cn(button, "text-primary hover:text-primary-hover")}
          >
            <span>{paper().label}</span>
            <Icon name="link" />
          </a>
        </div>
      </section>
    </dialog>
  )
}
