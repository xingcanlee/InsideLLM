import type { View } from "../controller"
import { For, untrack } from "solid-js"
import { graphFor } from "../domain/graph"
import { outputProjection, sharing, draftContext } from "../domain/mechanisms/flash"
import { cn, panel } from "./styles"
import { Formula } from "./Formula"
import { Icon } from "../visuals"

// Drill into the very same operator used by the graph, including across phase changes.
export function AttentionDetails(p: View) {
  const { m, l, phase } = p.ctx,
    step = untrack(p.c.step)
  if (!m.flash || step.id !== "attn") return null
  const plan = sharing(m, l),
    o = outputProjection(m)
  const ops = graphFor(m, l, step, phase)
  const draft = l.draft ? draftContext(m, l) : null
  const prefill = draft && phase === "prefill"
  const stages = prefill ? ops : ops.filter((op) => ["inverse", "wo-a", "out"].includes(op.id))
  return (
    <section class={cn(panel, "csa px-5 py-4 @max-[530px]:px-3")}>
      <div class="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h3 class="text-ui font-semibold text-ink">{prefill ? "上下文 KV 写入" : "分组输出投影"}</h3>
        <span class="text-caption text-soft">
          {prefill ? draft.stages : `${o.groups} 组，每组 ${o.heads} 个头`}
        </span>
      </div>
      <div
        class={cn(
          "grid gap-2.5 @max-[530px]:gap-1.5",
          prefill ? "grid-cols-5 @max-[530px]:grid-cols-1" : "grid-cols-3",
        )}
      >
        <For each={stages}>
          {(op, i) => {
            const { id } = op
            const dims: Record<string, string> = {
              inverse: `${m.heads} \\times ${m.width}`,
              "wo-a": `${o.width} \\to ${o.rank}`,
              out: `${o.joined} \\to ${m.dim}`,
              main: `${draft ? m.spark!.targets.length * m.dim : 0} \\to ${m.dim}`,
              kvnorm: String(m.width),
              "kv-rope": String(m.width),
              kvproj: `${m.dim} \\to ${m.width}`,
              cache: `${m.window} \\times ${m.width}`,
            }
            return (
              <button
                class={cn(
                  "relative flex flex-col items-center justify-center gap-1 rounded-md border border-line bg-surface-subtle px-1.5 py-2.5 text-caption font-medium text-ink transition-colors hover:border-primary-border hover:bg-primary-soft hover:text-primary @max-[530px]:text-[10px]",
                  prefill &&
                    "@max-[530px]:flex-row @max-[530px]:justify-between @max-[530px]:px-3 @max-[530px]:text-caption",
                )}
                onClick={() => p.c.update({ op: id })}
              >
                <span>{op.name}</span>
                <Formula tex={dims[id]} />
                {i() < stages.length - 1 && (
                  <span class="pointer-events-none absolute top-1/2 -right-[13px] z-10 -translate-y-1/2 text-soft @max-[530px]:hidden">
                    <Icon name="arrow" />
                  </span>
                )}
              </button>
            )
          }}
        </For>
      </div>
      {draft ? (
        <p class="mt-3 text-caption leading-relaxed text-soft">
          {draft.targets} 的层前输入经拼接投影后，分别写入各阶段的上下文缓存。
          {!prefill && `当前 ${draft.name} 读取自己的窗口和 ${draft.block} 个草稿位置。`}
        </p>
      ) : plan.indexed ? (
        <div class="mt-3 flex flex-wrap items-center gap-3 text-caption text-soft">
          <span>{plan.producer ? "本层计算长程 KV" : `复用 L${plan.kv} 的长程 KV`}</span>
          {plan.localIndex ? (
            <button
              class="font-medium text-primary hover:text-primary-hover hover:underline"
              onClick={() => p.c.update({ op: "index-weights" })}
            >
              {plan.reselect ? "重算 Top-K" : "计算 Top-K"} · Indexer / {m.indexHeads} 头加权
            </button>
          ) : (
            <span>{`复用 L${plan.index} 的 Top-K`}</span>
          )}
          {plan.publishes && (
            <button
              class="font-medium text-primary hover:text-primary-hover hover:underline"
              onClick={() => p.c.update({ op: "blocks" })}
            >
              候选池上限 <Formula tex={`${m.candidate!.blocks} \\times ${m.candidate!.size}`} />
            </button>
          )}
        </div>
      ) : null}
    </section>
  )
}
