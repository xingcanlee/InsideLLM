import { createMemo, For, Show } from "solid-js"
import { queryBounds } from "../domain/attention-lab/budget"
import { sceneForLayer } from "../domain/attention-lab/scenes"
import { groupQueries } from "../domain/mechanisms/attention"
import { inLoop } from "../domain/model"
import type { View } from "../controller"
import { graphFor } from "../domain/graph"
import { nodeRole } from "../domain/mechanisms/operatorDetails"
import { logicalShape, shapeSymbols } from "../domain/mechanisms/operators"
import type { Step } from "../domain/steps"
import { Icon } from "../visuals"
import { Value } from "./Formula"
import { Facts } from "./Facts"
import { sectionHeading } from "./styles"

// Keep symbolic graph shapes and show the bound for this token separately.
// Loop layers have two score matrices. The draft block is read in addition to the context window.
function ScoreBound(p: View) {
  const { m, l } = p.ctx
  const loop = inLoop(m, l)
  const bounds = createMemo(() => queryBounds({ scene: sceneForLayer(l), m, l }, p.c.route.token + 1))
  const breakdown = createMemo(() => {
    const { windowEntries, mainReadUpperBound } = bounds().budget
    if (loop) return `第二轮可见 KV 上限 · 首轮稀疏 ${bounds().first} + 本轮滑窗 ${windowEntries}`
    if (l.draft) return `可见 KV · 上下文滑窗 ${windowEntries} + Draft ${m.spark!.block}`
    if (l.ratio) return `可见 KV 上限 · 滑窗 ${windowEntries} + 全局 ${mainReadUpperBound - windowEntries}`
    if (l.attention === "MSA")
      return `可见 KV 上限 · 历史块内 ${mainReadUpperBound - windowEntries} + 当前块内 ${windowEntries}`
    if (l.attention === "QSA")
      return `可见 KV 上限 · 完整块内 ${mainReadUpperBound - windowEntries} + 未完成块内 ${windowEntries}`
    if (l.attention === "GQA") {
      const group = p.c.route.group
      return `KV 组 ${group} 对应 ${groupQueries(m, group)}`
    }
    return ""
  })
  return (
    <div class="mb-4 flex flex-wrap items-baseline gap-x-3 gap-y-1 text-ui text-body">
      <span>单步注意力打分形状上限</span>
      <For each={loop ? ["attn-score", "pass-score"] : ["attn-score"]}>
        {(op, i) => (
          <button
            type="button"
            data-score-bound={op}
            class="inline-flex items-center gap-0.5 font-medium text-primary hover:underline [&>svg]:size-3"
            onClick={() => p.c.update({ op })}
          >
            {loop && (i() ? "第二轮 " : "第一轮 ")}
            {bounds().heads} × {i() ? bounds().second : bounds().first}
            <Icon name="next" />
          </button>
        )}
      </For>
      <Show when={breakdown()}>
        {(terms) => <span class="basis-full text-caption text-soft">{terms()}</span>}
      </Show>
    </div>
  )
}

export function TensorPanel(p: View & { step: Step }) {
  const { m, l, phase } = p.ctx
  const ops = graphFor(m, l, p.step, phase)
  const origins = {
    input: "输入",
    cache: "缓存",
    carried: "复用",
    boundary: "跨层传递",
    reference: "引用",
    hash: "",
    reshape: "",
    compute: "",
  }
  const symbols = shapeSymbols(ops.map(logicalShape).join(" "))
  return (
    <>
      {p.step.id === "attn" && ops.some((op) => op.id === "attn-score") && <ScoreBound {...p} />}
      <div class="flex flex-wrap items-baseline justify-between gap-2">
        <h4 class={sectionHeading}>算子与输出形状</h4>
        <span class="text-caption text-soft">点击行查看算子图与公式</span>
      </div>
      <p class="mb-2 text-caption leading-relaxed text-soft">省略 Batch 维度。{symbols && symbols + "。"}</p>
      <For each={ops}>
        {(op) => (
          <button
            type="button"
            data-tensor={op.id}
            class="flex w-full flex-wrap items-center gap-x-2 gap-y-1 border-b border-line-subtle py-2 text-left text-ui hover:bg-surface-subtle"
            onClick={() => p.c.update({ op: op.id })}
          >
            <span class="font-medium text-primary">{op.name}</span>
            {origins[nodeRole(op)] && <small class="text-caption text-soft">{origins[nodeRole(op)]}</small>}
            {op.repeat && <small>{op.id === op.repeat.output ? "专家组" : "单专家"}</small>}
            <span class="ml-auto flex items-center gap-1 text-ink [&>svg]:text-soft">
              <Value text={logicalShape(op)} />
              <Icon name="next" />
            </span>
          </button>
        )}
      </For>
      <h4 class={sectionHeading}>模块维度与配置</h4>
      <Facts rows={p.step.rows} />
    </>
  )
}
