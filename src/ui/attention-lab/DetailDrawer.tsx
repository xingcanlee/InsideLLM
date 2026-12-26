import { For, Show, createEffect, createMemo } from "solid-js"
import { SCENE_MAP, type LabLesson, type LabStep, type SceneId } from "../../domain/attention-lab/scenes"
import { implementations, type Implementation } from "../../domain/mechanisms/sources"
import { attentionHeads, label, nameOf, type Layer, type Model, type Phase } from "../../domain/model"
import { stepsFor } from "../../domain/steps"
import catalog from "../../generated/catalog.json"
import { Icon } from "../../visuals"
import { Formula } from "../Formula"
import { button, cn, dialogHeader, dialogStyle, iconButton, paragraph, primaryButton } from "../styles"
import { attentionColor } from "../tokens"
import type { BuildStep } from "./flow/spec"

const SCENE_PAPERS: Record<SceneId, { label: string; url: string }> = {
  dense: { label: "Attention Is All You Need (arXiv:1706.03762)", url: "https://arxiv.org/abs/1706.03762" },
  rope: { label: "RoFormer / RoPE (arXiv:2104.09864)", url: "https://arxiv.org/abs/2104.09864" },
  heads: { label: "GQA (arXiv:2305.13245)", url: "https://arxiv.org/abs/2305.13245" },
  swa: { label: "Mistral SWA (arXiv:2310.06825)", url: "https://arxiv.org/abs/2310.06825" },
  mla: { label: "DeepSeek-V2 MLA (arXiv:2405.04434)", url: "https://arxiv.org/abs/2405.04434" },
  dsa: { label: "DeepSeek-V3.2 / DSA", url: "https://arxiv.org/abs/2502.11089" },
  blocks: { label: "Native Sparse Attention (arXiv:2502.11089)", url: "https://arxiv.org/abs/2502.11089" },
  compression: {
    label: "Compressed & Hierarchical Sparse Attention",
    url: "https://arxiv.org/abs/2502.11089",
  },
  csa2: { label: "Cross-Layer KV & Candidate Pool Reselection", url: "https://arxiv.org/abs/2405.12981" },
  delta: { label: "Gated Delta Networks (arXiv:2412.06464)", url: "https://arxiv.org/abs/2412.06464" },
}

function sourceUrl(source: Implementation): string {
  if (source.backend === "SGLang") return source.path
  const base =
    source.backend === "Ascend"
      ? `vllm-ascend/blob/${catalog.ascend}/vllm_ascend/`
      : `vllm/blob/${catalog.vllm}/vllm/`
  return "https://github.com/vllm-project/" + base + source.path
}

function LabSourceCard(p: { source: Implementation }) {
  const revision = () =>
    p.source.backend === "vLLM" ? catalog.vllm : p.source.backend === "Ascend" ? catalog.ascend : undefined
  return (
    <div class="border-l-2 border-primary-border bg-surface-subtle/40 transition-colors hover:bg-surface-subtle/80">
      <a href={sourceUrl(p.source)} target="_blank" rel="noreferrer" class="block px-3.5 py-2.5">
        <span class="flex items-center gap-1.5 text-caption font-semibold text-primary">
          <span>
            {p.source.backend} · {revision() ? "源码" : "技术说明"}
          </span>
          <Icon name="link" />
          <Show when={revision()}>
            {(rev) => (
              <code class="ml-auto font-mono text-caption font-normal text-soft" title={rev()}>
                {rev().slice(0, 8)}
              </code>
            )}
          </Show>
        </span>
        <span class="mt-1 block font-mono text-caption font-semibold text-ink">{p.source.title}</span>
        <Show when={revision()}>
          <code class="mt-0.5 block font-mono text-caption break-all text-soft">{p.source.path}</code>
        </Show>
      </a>
      <Show when={p.source.note}>
        <p class="px-3.5 pt-0.5 pb-2.5 text-caption leading-relaxed text-body">{p.source.note}</p>
      </Show>
    </div>
  )
}

export function DetailDrawer(p: {
  open: boolean
  lesson: LabLesson
  step: LabStep
  flowSteps?: BuildStep[]
  activeFlowStage?: number
  model: Model
  layer: Layer
  bound: boolean
  phase: Phase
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

  createEffect(
    () => p.open,
    (open) => {
      if (!dialog) return
      if (open && !dialog.open) dialog.showModal()
      else if (!open && dialog.open) dialog.close()
    },
  )

  const sceneMeta = createMemo(() => SCENE_MAP[p.lesson.scene])
  const paper = createMemo(() => SCENE_PAPERS[p.lesson.scene])

  const sources = createMemo(() => {
    const attnStep =
      stepsFor(p.model, p.layer, p.phase).find((s) => s.id === "attn") ??
      stepsFor(p.model, p.layer, p.phase)[0]
    if (!attnStep) return []
    const path = p.layer.attention === "DSA" || p.layer.attention === "CSA2" ? 1 : 0
    return implementations(p.model, p.layer, attnStep, p.phase, path)
  })

  const overlayChips = createMemo(() => {
    const ov = p.lesson.overlays
    const chips: { label: string; detail: string }[] = []
    if (ov.qkNorm !== "none") {
      chips.push({ label: "QK-Norm", detail: ov.qkNorm === "head" ? "按头 RMSNorm" : "按层 RMSNorm" })
    }
    if (ov.noPE) {
      chips.push({ label: "NoPE", detail: "无位置编码分支" })
    }
    if (ov.outputGate) {
      chips.push({ label: "Output Gate", detail: "输出门控缩放" })
    }
    if (ov.sink) {
      chips.push({ label: "Attention Sink", detail: "可学习汇聚偏置" })
    }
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

  const specRows = createMemo((): [string, string][] => {
    const m = p.model
    const l = p.layer
    const rows: [string, string][] = [
      ["模型 / 层", `${nameOf(m)} · ${label(l)}`],
      ["注意力机制", l.attention],
      ["隐藏维度", `d = ${m.dim}`],
      ["查询头 / KV 头", `${attentionHeads(m, l)} / ${m.kvHeads}`],
      ["每头维度", String(m.width)],
    ]
    if (m.kvRank > 0) rows.push(["MLA KV 秩", `${m.kvRank} (+ ${m.rope} RoPE)`])
    if (m.window > 0) rows.push(["滑窗长度", String(m.window)])
    if (m.budget > 0) rows.push(["稀疏 Top-K 预算", String(m.budget)])
    if (l.ratio > 0) rows.push(["压缩倍率", `${l.ratio}:1`])
    if (m.linear) {
      rows.push([
        "线性状态",
        `${m.linear.values} 头 × ${m.linear.kWidth} × ${m.linear.vWidth} (conv ${m.linear.kernel})`,
      ])
    }
    return rows
  })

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
        <button type="button" class={cn(iconButton, "ml-auto")} aria-label="关闭详情抽屉" onClick={p.onClose}>
          <Icon name="close" />
        </button>
      </div>

      <div class="scroll-surface flex h-[calc(100dvh-54px)] flex-col gap-6 overflow-y-auto overscroll-contain p-5 max-sm:p-3.5">
        <Show when={(p.flowSteps?.length ?? 0) > 0}>
          <section>
            <h4 class="mb-3 text-ui font-semibold text-ink">逐步公式推演</h4>
            <ol class="space-y-2.5">
              <For each={p.flowSteps}>
                {(fs, idx) => {
                  const isCurrent = () => idx() === (p.activeFlowStage ?? 0)
                  return (
                    <li
                      aria-current={isCurrent() ? "step" : undefined}
                      class={cn("px-3 py-1", isCurrent() && "bg-primary-soft/50")}
                    >
                      <div
                        class={cn("text-caption font-semibold", isCurrent() ? "text-primary" : "text-ink")}
                      >
                        {fs.label}
                      </div>
                      <div class="my-1 scroll-surface overflow-x-auto text-ink">
                        <Formula tex={fs.formulaTex} />
                      </div>
                      <p class="text-caption leading-relaxed text-soft">{fs.caption}</p>
                    </li>
                  )
                }}
              </For>
            </ol>
          </section>
        </Show>

        <section>
          <div class="mb-2 flex flex-wrap items-baseline gap-2">
            <span
              class="font-mono text-caption font-semibold"
              style={{ color: attentionColor(p.layer.attention) }}
            >
              {sceneMeta().badge}
            </span>
            <h3 class="text-subhead font-semibold tracking-[-0.014em] text-ink">{p.step.title}</h3>
          </div>

          <div class="my-3 scroll-surface overflow-x-auto border-y border-line-subtle bg-surface-subtle/35 px-3 py-3.5 text-center">
            <Formula tex={p.step.formula} display />
          </div>

          <p class={paragraph}>{p.step.summary}</p>

          <div class="mt-3 flex flex-wrap items-center gap-2">
            <button
              type="button"
              class={primaryButton}
              onClick={() => {
                p.onClose()
                p.onOpenOperators(p.step.opIds[0] ?? "attn-score")
              }}
            >
              <Icon name="graph" />
              <span>在算子图中查看</span>
            </button>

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

          <dl class="divide-y divide-line-subtle/80">
            <For each={specRows()}>
              {([k, v]) => (
                <div class="flex items-baseline justify-between gap-3 py-2 text-caption">
                  <dt class="text-soft">{k}</dt>
                  <dd class="text-right font-mono font-medium text-ink tabular-nums">{v}</dd>
                </div>
              )}
            </For>
          </dl>
        </section>

        <section class="border-t border-line-subtle pt-5">
          <div class="mb-3 flex items-baseline justify-between gap-2">
            <h4 class="text-ui font-semibold text-ink">推理框架真实实现</h4>
            <span class="text-caption text-soft">vLLM / Ascend / SGLang</span>
          </div>
          <div class="grid gap-3">
            <For
              each={sources()}
              fallback={<p class="py-2 text-caption text-soft">当前参照模型暂无对应的开源推理框架锚点。</p>}
            >
              {(source) => <LabSourceCard source={source} />}
            </For>
          </div>
        </section>
      </div>
    </dialog>
  )
}
