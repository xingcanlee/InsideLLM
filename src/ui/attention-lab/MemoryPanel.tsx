import { For, Show, createMemo } from "solid-js"
import { computeBudget, formatBytes, formatContext } from "../../domain/attention-lab/budget"
import type { LabLesson } from "../../domain/attention-lab/scenes"
import { sharing } from "../../domain/mechanisms/flash"
import { label, nameOf, pressed, type Layer, type Model } from "../../domain/model"
import { Formula } from "../Formula"
import { badge, cn, inputStyle, panel, segmented, segmentedItem } from "../styles"
import { attentionColor, attentionWash } from "../tokens"

const PRESETS = [1, 8, 128, 4096, 131072, 1048576] as const

function PhysicalLayoutDiagram(p: { m: Model; l: Layer; isRecurrent: boolean; contextLen: number }) {
  const attn = () => p.l.attention
  const isLinear = () => p.isRecurrent || attn() === "GDN" || attn() === "KDA"
  const isWindowOrHybrid = () =>
    !isLinear() && (attn() === "SWA" || attn() === "CSA" || attn() === "HCA" || attn() === "CSA2")
  const plan = createMemo(() => sharing(p.m, p.l))
  const consumers = createMemo(() =>
    p.m.layers.filter((t) => t.index > p.l.index && (t.kv === p.l.index || t.selection === p.l.index)),
  )

  return (
    <div class="rounded-xl border border-line bg-surface-subtle/50 p-3.5">
      <div class="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <span class="text-caption font-semibold text-ink">物理显存组织示意图</span>
        <span
          class="rounded-md px-2 py-0.5 font-mono text-[11px] font-medium"
          style={{
            color: attentionColor(isLinear() ? "GDN" : attn()),
            "background-color": attentionWash(isLinear() ? "GDN" : attn()),
          }}
        >
          {isLinear()
            ? "固定递归状态矩阵"
            : isWindowOrHybrid()
              ? "环形窗口 + 长程缓存池"
              : "PagedAttention 分页块表"}
        </span>
      </div>

      <Show when={isLinear()}>
        <div class="flex flex-wrap items-center gap-3 text-caption">
          <div class="flex items-center gap-1.5">
            <For each={[0, 1, 2, 3]}>
              {(h) => (
                <div class="flex flex-col items-center gap-1 rounded-lg border border-mech-linear-pale bg-mech-linear-wash px-2 py-1.5">
                  <div class="grid grid-cols-3 gap-0.5">
                    {[0, 1, 2, 3, 4, 5, 6, 7, 8].map((cell) => (
                      <span
                        class="size-2 rounded-[2px]"
                        style={{
                          "background-color":
                            (cell + h) % 3 === 0
                              ? "var(--color-mech-linear)"
                              : "var(--color-mech-linear-pale)",
                        }}
                      />
                    ))}
                  </div>
                  <span class="font-mono text-[10px] text-soft">h{h}</span>
                </div>
              )}
            </For>
          </div>
          <div class="min-w-[180px] flex-1 space-y-1 text-body">
            <div>
              每层仅维护固定张量 <Formula tex="H_v \times d_k \times d_v" />
              （当前模型{" "}
              <span class="font-mono text-ink">
                {p.m.linear
                  ? `${p.m.linear.values} × ${p.m.linear.kWidth} × ${p.m.linear.vWidth}`
                  : `${p.m.heads} × ${p.m.width} × ${p.m.width}`}
              </span>
              ）
            </div>
            <p class="text-soft">
              无论上下文从 1 增长到 {formatContext(p.m.context)}，状态显存保持常数{" "}
              <Formula tex="\mathcal{O}(1)" />
              ，无需按 Token 增长 KV 块。
            </p>
          </div>
        </div>
      </Show>

      <Show when={isWindowOrHybrid()}>
        <div class="space-y-2.5 text-caption">
          <div class="flex flex-wrap items-center gap-2">
            <span class="font-medium text-ink">
              环形滑窗写槽 <Formula tex="t \bmod W" />
            </span>
            <div class="flex flex-wrap items-center gap-1">
              {[0, 1, 2, 3, 4, 5, 6, 7].map((slot) => {
                const win = Math.max(1, p.m.window || 4096)
                const activeSlot = (p.contextLen - 1) % 8
                return (
                  <span
                    class={cn(
                      "flex h-6 w-7 items-center justify-center rounded border font-mono text-[10px]",
                      slot === activeSlot
                        ? "border-mech-linear bg-mech-linear font-bold text-primary-fg"
                        : "border-mech-linear-pale bg-mech-linear-wash text-ink",
                    )}
                    title={`Window size W=${win}`}
                  >
                    {slot}
                  </span>
                )
              })}
            </div>
            <span class="font-mono text-soft">W = {formatContext(p.m.window || 4096)}</span>
          </div>

          <Show when={attn() !== "SWA"}>
            <div class="flex flex-wrap items-center gap-1.5 border-t border-line-subtle pt-2">
              <span class="font-medium text-ink">长程 KV 归属：</span>
              <span class={badge}>
                {plan().producer
                  ? `生产者 · ${label(p.l)}（本层写入长程池）`
                  : plan().reuseKV
                    ? `消费者 · 复用 L${p.l.kv} KV`
                    : `独立长程池 · ${p.l.ratio ? `${p.l.ratio}:1 压缩` : "完整"}`}
              </span>
              <Show when={plan().reuseTopK}>
                <span class={badge}>复用 L{p.l.selection} Top-K</span>
              </Show>
              <Show when={consumers().length > 0}>
                <span class="text-soft">
                  下游复用：
                  {consumers()
                    .slice(0, 4)
                    .map((t) => label(t))
                    .join(" / ")}
                  {consumers().length > 4 ? ` 等 ${consumers().length} 层` : ""}
                </span>
              </Show>
            </div>
          </Show>
        </div>
      </Show>

      <Show when={!isLinear() && !isWindowOrHybrid()}>
        <div class="grid grid-cols-1 gap-2 text-caption sm:grid-cols-[1fr_auto_1fr_auto_1fr] sm:items-center">
          <div class="rounded-lg border border-line bg-paper p-2">
            <div class="mb-1 font-medium text-ink">逻辑块（Logical Blocks）</div>
            <div class="flex gap-1">
              {["B0", "B1", "B2", "B3"].map((b) => (
                <span class="flex-1 rounded border border-mech-attn-pale bg-mech-attn-wash py-1 text-center font-mono text-[11px] text-ink">
                  {b}
                </span>
              ))}
            </div>
          </div>
          <span class="hidden text-center font-mono text-soft sm:block">
            <Formula tex="\longrightarrow" />
          </span>
          <div class="rounded-lg border border-line bg-paper p-2">
            <div class="mb-1 font-medium text-ink">块映射表（Block Table）</div>
            <div class="grid grid-cols-2 gap-1 font-mono text-[11px] text-body">
              <span>
                <Formula tex="0 \to \#14" />
              </span>
              <span>
                <Formula tex="1 \to \#07" />
              </span>
              <span>
                <Formula tex="2 \to \#29" />
              </span>
              <span>
                <Formula tex="3 \to \#03" />
              </span>
            </div>
          </div>
          <span class="hidden text-center font-mono text-soft sm:block">
            <Formula tex="\longrightarrow" />
          </span>
          <div class="rounded-lg border border-line bg-paper p-2">
            <div class="mb-1 font-medium text-ink">
              物理块（{p.m.kvRank > 0 ? "共享低秩 Latent" : "K/V Page"}）
            </div>
            <div class="flex gap-1">
              {["#03", "#07", "#14", "#29"].map((b) => (
                <span
                  class="flex-1 rounded border py-1 text-center font-mono text-[11px] text-ink"
                  style={{
                    "border-color":
                      p.m.kvRank > 0 ? "var(--color-mech-linear-pale)" : "var(--color-mech-attn-pale)",
                    "background-color":
                      p.m.kvRank > 0 ? "var(--color-mech-linear-wash)" : "var(--color-mech-attn-wash)",
                  }}
                >
                  {b}
                </span>
              ))}
            </div>
          </div>
        </div>
      </Show>
    </div>
  )
}

export function MemoryPanel(p: {
  lesson: LabLesson
  contextLen: number
  kvGroups?: number | null
  onChangeContext: (n: number) => void
}) {
  const m = () => p.lesson.m
  const l = () => p.lesson.l

  const presets = createMemo(() => {
    const maxCtx = m().context
    const filtered = PRESETS.filter((v) => v <= maxCtx)
    if (!filtered.includes(maxCtx as (typeof PRESETS)[number])) {
      return [...filtered, maxCtx]
    }
    return [...filtered]
  })

  const currentBudget = createMemo(() => computeBudget(p.lesson, p.contextLen, p.kvGroups ?? undefined))

  const scaleBars = createMemo(() => {
    const maxCtx = m().context
    const points = [
      { key: "1", label: "1", ctx: 1, active: false },
      { key: "4k", label: "4K", ctx: Math.min(4096, maxCtx), active: false },
      { key: "cur", label: `当前 (${formatContext(p.contextLen)})`, ctx: p.contextLen, active: true },
      { key: "max", label: `最大 (${formatContext(maxCtx)})`, ctx: maxCtx, active: false },
    ]
    const evaluated = points.map((pt) => ({
      ...pt,
      budget: computeBudget(p.lesson, pt.ctx, p.kvGroups ?? undefined),
    }))
    const peak = Math.max(1, ...evaluated.map((e) => e.budget.storageBytes))
    return evaluated.map((e) => ({
      ...e,
      ratio: Math.max(3, Math.round((e.budget.storageBytes / peak) * 100)),
    }))
  })

  return (
    <section class={cn(panel, "mt-2.5 p-4 max-sm:p-3")} aria-label="单层显存与访存预算">
      <div class="mb-3 flex flex-wrap items-center justify-between gap-2.5 border-b border-line-subtle pb-3">
        <div>
          <h3 class="text-ui font-semibold text-ink">
            真实模型上下文（影响下方显存与访存估算，不改变上方微型教学矩阵）
          </h3>
          <p class="mt-0.5 text-caption text-soft">
            参照 {nameOf(m())} · {label(l())}（{l().attention}），按 BF16 等效字节估算单层主存储与单步 Decode
            读宽
          </p>
        </div>

        <div class="flex flex-wrap items-center gap-2">
          <div class={segmented}>
            <For each={presets()}>
              {(val) => (
                <button
                  type="button"
                  class={cn(segmentedItem, "font-mono")}
                  aria-pressed={pressed(p.contextLen === val)}
                  onClick={() => p.onChangeContext(val)}
                >
                  {formatContext(val)}
                </button>
              )}
            </For>
          </div>
          <label class="inline-flex items-center gap-1.5 text-caption text-soft">
            <span>自定义</span>
            <input
              type="number"
              min={1}
              max={m().context}
              value={p.contextLen}
              aria-label="自定义上下文长度"
              class={cn(inputStyle, "h-8 w-24 px-2 text-right font-mono text-caption")}
              onChange={(e) => {
                const n = Math.round(e.currentTarget.valueAsNumber)
                if (Number.isFinite(n) && n >= 1) {
                  p.onChangeContext(Math.min(m().context, Math.max(1, n)))
                } else {
                  e.currentTarget.value = String(p.contextLen)
                }
              }}
            />
          </label>
        </div>
      </div>

      <div class="mb-4 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
        <div class="rounded-xl border border-line bg-surface-subtle/50 p-3">
          <div class="text-caption text-soft">主存储（BF16 等效）</div>
          <div class="mt-1 flex items-baseline gap-2">
            <span class="font-mono text-heading font-bold text-ink tabular-nums">
              {formatBytes(currentBudget().storageBytes)}
            </span>
            <Show when={currentBudget().savingRatio > 1.05}>
              <span class="rounded bg-status-ok-bg px-1.5 py-0.5 font-mono text-[11px] font-medium text-status-ok-fg">
                较 MHA 省 {currentBudget().savingRatio.toFixed(1)}×
              </span>
            </Show>
          </div>
          <div class="mt-0.5 text-caption text-soft">
            {currentBudget().storageLabel} · {currentBudget().complexityLabel}
          </div>
        </div>

        <div class="rounded-xl border border-line bg-surface-subtle/50 p-3">
          <div class="text-caption text-soft">本层索引打分</div>
          <div class="mt-1 font-mono text-heading font-bold text-ink tabular-nums">
            {currentBudget().indexerScoredEntries > 0
              ? `${formatContext(currentBudget().indexerScoredEntries)} 项`
              : "0（无本层索引）"}
          </div>
          <div class="mt-0.5 text-caption text-soft">
            {currentBudget().candidatePoolEntries > 0
              ? `候选池上限 ${formatContext(currentBudget().candidatePoolEntries)} 项`
              : currentBudget().indexerScoredEntries > 0
                ? "单步筛选需遍历的索引条目数"
                : currentBudget().isRecurrent
                  ? "递归状态机无需索引筛选"
                  : "直接读取全部或复用上游 Top-K"}
          </div>
        </div>

        <div class="rounded-xl border border-line bg-surface-subtle/50 p-3">
          <div class="text-caption text-soft">主注意力读取上限</div>
          <div class="mt-1 font-mono text-heading font-bold text-ink tabular-nums">
            {currentBudget().isRecurrent
              ? "1 份固定状态"
              : `${formatContext(currentBudget().mainReadUpperBound)} pos`}
          </div>
          <div class="mt-0.5 text-caption text-soft">
            {currentBudget().windowEntries > 0 && currentBudget().longEntries > 0
              ? `局部窗口 ${formatContext(currentBudget().windowEntries)} + 长程池 ${formatContext(currentBudget().longEntries)}`
              : currentBudget().windowEntries > 0
                ? `局部窗口上限 ${formatContext(currentBudget().windowEntries)}`
                : `单步最多参与主注意力打分的槽数`}
          </div>
        </div>
      </div>

      <div class="mb-4 space-y-2">
        <div class="flex items-center justify-between text-caption">
          <span class="font-semibold text-ink">单层 BF16 等效存储随上下文变化</span>
          <span class="font-mono text-soft">模型上限 {formatContext(m().context)}</span>
        </div>
        <div class="grid gap-1.5">
          <For each={scaleBars()}>
            {(row) => (
              <div class="grid grid-cols-[104px_minmax(0,1fr)_82px] items-center gap-2 text-caption">
                <span
                  class={cn("truncate font-mono", row.active ? "font-semibold text-primary" : "text-soft")}
                >
                  {row.label}
                </span>
                <div class="h-3 overflow-hidden rounded-full bg-surface-muted">
                  <div
                    class="h-full rounded-full transition-all"
                    style={{
                      width: `${row.ratio}%`,
                      "background-color": row.active
                        ? "var(--color-primary)"
                        : attentionColor(currentBudget().isRecurrent ? "GDN" : l().attention),
                      opacity: row.active ? 1 : 0.65,
                    }}
                  />
                </div>
                <span class="text-right font-mono text-ink tabular-nums">
                  {formatBytes(row.budget.storageBytes)}
                </span>
              </div>
            )}
          </For>
        </div>
      </div>

      <PhysicalLayoutDiagram
        m={m()}
        l={l()}
        isRecurrent={currentBudget().isRecurrent}
        contextLen={p.contextLen}
      />
    </section>
  )
}
