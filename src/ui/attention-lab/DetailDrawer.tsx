import { useModal } from "../useModal"
import { ModuleLinks } from "../ModuleLinks"
import { href, initial } from "../../domain/navigation"
import { For, Show, createMemo } from "solid-js"
import { SCENE_MAP, type LabLesson, type SceneId } from "../../domain/attention-lab/scenes"
import { groupQueries } from "../../domain/mechanisms/attention"
import { implementations } from "../../domain/mechanisms/sources"
import { label, nameOf, type Layer, type Model, type Phase } from "../../domain/model"
import { graphFor } from "../../domain/graph"
import { stepsFor } from "../../domain/steps"
import { SourceGroups } from "../SourceCard"
import { Icon } from "../../visuals"
import { Facts } from "../Facts"
import { Disclosure } from "../Disclosure"
import { Formula } from "../Formula"
import { button, cn, dialogHeader, dialogStyle, iconButton, paragraph, primaryButton } from "../styles"
import type { Dimensions } from "./flow/dimensions"
import { modulePath, type BuildStep } from "./flow/spec"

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
  flowSteps: BuildStep[]
  activeFlowStage: number
  queryNote?: string
  model: Model
  layer: Layer
  contextLen: number
  group: number
  bound: boolean
  phase: Phase
  pending: boolean
  onClose: () => void
  onOpenOperators: (opId: string) => void
}) {
  let dialog!: HTMLDialogElement
  let backdropPress = false

  function outside(e: MouseEvent) {
    const b = dialog.getBoundingClientRect()
    return (
      e.target === dialog &&
      (e.clientX < b.left || e.clientX >= b.right || e.clientY < b.top || e.clientY >= b.bottom)
    )
  }

  useModal(
    () => dialog,
    (node) => node.querySelector('[aria-current="step"]')?.scrollIntoView({ block: "nearest" }),
  )

  const sceneMeta = createMemo(() => SCENE_MAP[p.lesson.scene])
  const paper = createMemo(() => SCENE_PAPERS[p.lesson.scene])

  const attnStep = createMemo(() => stepsFor(p.model, p.layer, p.phase).find((s) => s.id === "attn")!)
  const activeStep = createMemo(() => p.flowSteps[p.activeFlowStage])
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
    ...initial(p.model, p.layer, "decode", "attn", p.contextLen - 1),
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
      chips.push({ label: "Attention Sink", detail: "可学习汇聚偏置" })
    }
    if (ov.groupedWo) chips.push({ label: "分组输出", detail: "分组低秩输出投影" })
    if (ov.inverseRope) {
      chips.push({ label: "Inv-RoPE", detail: "输出前逆旋转还原" })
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
      chips.push({ label: `候选池 · L${ov.candidatePool}`, detail: "块级候选池供二次重筛" })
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
      aria-label="公式与实现详情"
      class={cn(
        dialogStyle,
        "my-0 mr-0 ml-auto h-dvh max-h-dvh w-[min(460px,95vw)] rounded-none rounded-l-2xl border-y-0 border-r-0",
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
      <div class={dialogHeader}>
        <span class="text-primary">
          <Icon name="formula" />
        </span>
        <b class="truncate">公式与后端实现</b>
        <Show when={p.pending}>
          <output class="text-caption text-primary">正在加载…</output>
        </Show>
        <button type="button" class={cn(iconButton, "ml-auto")} aria-label="关闭详情抽屉" onClick={p.onClose}>
          <Icon name="close" />
        </button>
      </div>

      <div class="scroll-surface flex h-[calc(100dvh-54px)] flex-col gap-6 overflow-y-auto overscroll-contain p-5 max-sm:p-3.5">
        <section>
          <h4 class="mb-3 text-ui font-semibold text-ink">{sceneMeta().badge} · 逐步公式推演</h4>
          <Show when={!p.bound}>
            <p class="mb-3 text-caption text-soft">
              上图与公式采用教学示例。算子和源码取自 {nameOf(p.model)} · {label(p.layer)}（{p.layer.attention}
              ），维度与执行路径可能不同。
            </p>
          </Show>
          <Disclosure class="mb-2" label="张量维度对照" meta={p.bound ? "当前模型" : "教学示例"}>
            <p class="mb-2 text-caption leading-relaxed text-body">
              {p.lesson.scene === "rope"
                ? "图中按单头、单个位置标注。"
                : "分头后的轴依次为批量、头数、位置数、头宽。Prefill 输入 N 个位置，Decode 每条序列输入 1 个位置。"}
              权重由整个批次共用。图中标注逻辑形状，色块仅作示意。实际实现可以合并词元或分页存储。
            </p>
            <dl class="grid grid-cols-[auto_1fr] items-baseline gap-x-4 gap-y-1 text-caption">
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
          <ol class="space-y-2.5">
            <For each={p.flowSteps}>
              {(fs, idx) => {
                const isCurrent = () => idx() === p.activeFlowStage
                return (
                  <li
                    aria-current={isCurrent() ? "step" : undefined}
                    class={cn("px-3 py-1", isCurrent() && "bg-primary-soft/50")}
                  >
                    <div class={cn("text-caption font-semibold", isCurrent() ? "text-primary" : "text-ink")}>
                      {fs.label}
                    </div>
                    <div class="my-1 scroll-surface overflow-x-auto overflow-y-hidden py-1 text-ink">
                      <Formula tex={fs.formulaTex} />
                    </div>
                    <p class="text-caption leading-relaxed text-soft">{fs.caption}</p>
                    <Show when={isCurrent()}>
                      <div class="my-2">
                        <Show when={p.queryNote}>
                          {(note) => <p class="mb-2 text-caption text-primary tabular-nums">{note()}</p>}
                        </Show>
                        <Show
                          when={target()}
                          fallback={<p class="text-caption text-soft">当前层未单独建模这一步的算子。</p>}
                        >
                          {(match) => (
                            <Show
                              when={match().source}
                              fallback={
                                <button
                                  type="button"
                                  class={primaryButton}
                                  onClick={() => p.onOpenOperators(match().op)}
                                >
                                  <Icon name="graph" />
                                  <span>{p.bound ? "在算子图中查看" : "在参照模型算子图中查看"}</span>
                                </button>
                              }
                            >
                              {(source) => (
                                <a
                                  class={primaryButton}
                                  href={href({
                                    ...initial(p.model, source(), "decode", "attn", p.contextLen - 1),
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
                  </li>
                )
              }}
            </For>
          </ol>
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

        <Disclosure label="相关推导" meta={`${p.lesson.steps.length} 步`}>
          <p class="mt-1 text-caption text-soft">以下为同类架构的通用推导，包含当前层可能未使用的分支。</p>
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
        <section class="border-t border-line-subtle pt-5">
          <div class="mb-2.5 flex items-baseline justify-between gap-2">
            <h4 class="text-ui font-semibold text-ink">
              {p.bound ? "已绑定层规格与特性" : "当前参照模型规格"}
            </h4>
            <span class="text-caption font-medium text-soft">{p.bound ? "已绑定" : "自由探索参照"}</span>
          </div>

          <Show when={overlayChips().length > 0}>
            <div class="mb-3 flex flex-wrap gap-x-3 gap-y-1 text-caption">
              <For each={overlayChips()}>
                {(chip) => (
                  <span title={chip.detail} class="inline-flex items-center gap-1.5 font-medium text-primary">
                    <span class="size-1.5 rounded-full bg-primary" aria-hidden="true" />
                    {chip.label}
                  </span>
                )}
              </For>
            </div>
          </Show>

          <Facts rows={specRows()} />
          <Show when={p.bound}>
            <div class="mt-3 flex flex-wrap items-center justify-between gap-2 text-caption">
              <span class="text-soft">本层详情 · 位置 {p.contextLen - 1}</span>
              <ModuleLinks
                route={moduleRoute()}
                label={label(p.layer) + " " + p.layer.attention}
                class="gap-x-4 font-medium [&_a]:py-1"
              />
            </div>
          </Show>
        </section>

        <section class="border-t border-line-subtle pt-5">
          <div class="mb-3 flex items-baseline justify-between gap-2">
            <h4 class="text-ui font-semibold text-ink">实现与参考资料</h4>
            <span data-source-layer={sourceLayer().index} class="text-caption text-soft">
              {target()?.source ? "来源层 " : ""}
              {label(sourceLayer())} · {sourceLayer().attention}
            </span>
          </div>
          <SourceGroups sources={sources()} />
        </section>
      </div>
    </dialog>
  )
}
