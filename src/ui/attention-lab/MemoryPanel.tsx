import { For, Show, createMemo } from "solid-js"
import { computeBudget, formatBytes, formatContext } from "../../domain/attention-lab/budget"
import type { LabLesson } from "../../domain/attention-lab/scenes"
import { sharing } from "../../domain/mechanisms/flash"
import { label, nameOf, pressed, type Layer, type Model } from "../../domain/model"
import { Disclosure } from "../Disclosure"
import { Formula } from "../Formula"
import { badge, cn, inputStyle, segmented, segmentedItem } from "../styles"
import { attentionColor } from "../tokens"
import { estimateSpecKvBytes, type ArchSpec } from "./flow/spec"

const PRESETS = [1, 8, 128, 4096, 8192, 131072, 1048576]

function PhysicalLayoutDiagram(p: { m: Model; l: Layer; isRecurrent: boolean; contextLen: number }) {
  const attn = () => p.l.attention
  const isLinear = () => p.isRecurrent || attn() === "GDN" || attn() === "KDA"
  const isWindowOrHybrid = () =>
    !isLinear() && (attn() === "SWA" || attn() === "CSA" || attn() === "HCA" || attn() === "CSA2")
  const slot = () => (p.contextLen - 1) % p.m.window
  const visibleSlots = createMemo(() => {
    if (!isWindowOrHybrid()) return []
    const count = Math.min(p.m.window, 5)
    const first = Math.min(Math.max(slot() - 2, 0), p.m.window - count)
    return Array.from({ length: count }, (_, i) => first + i)
  })
  const plan = createMemo(() => sharing(p.m, p.l))
  const consumers = createMemo(() =>
    p.m.layers.filter((t) => t.index > p.l.index && (t.kv === p.l.index || t.selection === p.l.index)),
  )

  return (
    <div class="border-t border-line-subtle pt-4">
      <div class="mb-3 flex flex-wrap items-center justify-between gap-2">
        <span class="text-caption font-semibold text-ink">物理显存组织示意图</span>
        <span
          class="font-mono text-caption font-medium"
          style={{ color: attentionColor(isLinear() ? "GDN" : attn()) }}
        >
          {isLinear()
            ? "固定递归状态矩阵"
            : isWindowOrHybrid()
              ? attn() === "SWA"
                ? "环形窗口"
                : "环形窗口 + 长程缓存池"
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
                  <span class="font-mono text-caption text-soft">h{h}</span>
                </div>
              )}
            </For>
          </div>
          <div class="min-w-[180px] flex-1 space-y-1 text-body">
            <div>
              递归状态 <Formula tex="H_v \times d_k \times d_v" />
              （当前模型{" "}
              <span class="font-mono text-ink">
                {p.m.linear
                  ? `${p.m.linear.values} × ${p.m.linear.kWidth} × ${p.m.linear.vWidth}`
                  : `${p.m.heads} × ${p.m.width} × ${p.m.width}`}
              </span>
              ），另计短卷积历史
            </div>
            <p class="text-soft">
              无论上下文从 1 增长到 {formatContext(p.m.context)}，状态显存保持常数 <Formula tex="O(1)" />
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
              <For each={visibleSlots()}>
                {(i) => (
                  <span
                    aria-current={i === slot() ? "true" : undefined}
                    class={cn(
                      "flex h-7 min-w-7 items-center justify-center rounded border px-1 font-mono text-caption",
                      i === slot()
                        ? "border-mech-linear bg-mech-linear font-bold text-primary-fg"
                        : i < p.contextLen
                          ? "border-mech-linear-pale bg-mech-linear-wash text-ink"
                          : "border-line text-soft",
                    )}
                  >
                    {i}
                  </span>
                )}
              </For>
            </div>
            <span class="font-mono text-soft">
              t = {p.contextLen - 1} · W = {p.m.window} · 写入槽 {slot()}
            </span>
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
                <span class="flex-1 rounded border border-mech-attn-pale bg-mech-attn-wash py-1 text-center font-mono text-caption text-ink">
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
            <div class="grid grid-cols-2 gap-1 font-mono text-caption text-body">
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
                  class="flex-1 rounded border py-1 text-center font-mono text-caption text-ink"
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
  example?: ArchSpec
  lesson: LabLesson
  contextLen: number
  kvGroups?: number | null
  onChangeContext: (n: number) => void
}) {
  const m = () => p.lesson.m
  const l = () => p.lesson.l

  const modelTitle = () => `${nameOf(m())} · ${label(l())} · ${l().attention}`
  const presets = createMemo(() => [...PRESETS.filter((n) => n < m().context), m().context])
  const budgetAt = (n: number) => computeBudget(p.lesson, n, p.kvGroups ?? undefined)
  const currentBudget = createMemo(() => budgetAt(p.contextLen))

  const indexNote = createMemo(() => {
    const b = currentBudget()
    const plan = sharing(m(), l())
    if (plan.reuseTopK) return `直接复用 L${plan.index} 的 Top-K`
    if (b.candidatePoolEntries) return `候选池上限 ${formatContext(b.candidatePoolEntries)} 项`
    if (b.indexerScoredEntries) return "单步筛选需遍历的索引条目数"
    if (l().attention === "CSA" || l().attention === "CSA2") return "尚无已完成的压缩槽"
    if (l().attention === "QSA" || l().attention === "DSA") return "暂无可筛选的完整历史块"
    return null
  })
  const readNote = createMemo(() => {
    const b = currentBudget()
    if (b.isRecurrent) return "递归矩阵与短卷积历史"
    const a = l().attention
    if (a === "QSA" || a === "MSA")
      return `选中块至多 ${b.mainReadUpperBound - b.windowEntries} 个位置 + 当前块 ${b.windowEntries}`
    if (b.windowEntries) {
      const extra = b.mainReadUpperBound - b.windowEntries
      return `局部窗口 ${b.windowEntries}` + (extra ? ` + 长程读取 ${extra}` : "")
    }
    return "单步最多参与主注意力打分的位置数"
  })

  const scaleBars = createMemo(() => {
    const max = m().context
    const spec = p.example
    const lengths = [...new Set([1, Math.min(4096, max), p.contextLen, max])].sort((a, b) => a - b)
    const rows = lengths.map((n) => ({
      active: n === p.contextLen,
      label: n % 1024 === 0 ? formatContext(n) : n.toLocaleString("en-US"),
      bytes: spec
        ? estimateSpecKvBytes(spec, n)
        : n === p.contextLen
          ? currentBudget().storageBytes
          : budgetAt(n).storageBytes,
    }))
    const peak = Math.max(1, ...rows.map((row) => row.bytes))
    return rows.map((row) => ({ ...row, width: (row.bytes / peak) * 100 }))
  })

  const layout = () => (
    <PhysicalLayoutDiagram
      m={m()}
      l={l()}
      isRecurrent={currentBudget().isRecurrent}
      contextLen={p.contextLen}
    />
  )
  const modelStats = () => (
    <>
      <p class="mb-4 text-caption text-soft">
        单层主缓存或递归状态与单步 Decode 读取上限，不含索引存储、分页开销与临时张量。
      </p>
      <Show when={p.kvGroups != null}>
        <p class="mb-4 text-caption text-primary">
          模拟使用 {p.kvGroups} 个 KV 头，参照模型实际为 {m().kvHeads} 个。
        </p>
      </Show>
      <div
        class={cn(
          "mb-6 grid grid-cols-1 divide-y divide-line-subtle sm:divide-x sm:divide-y-0",
          indexNote() ? "sm:grid-cols-3" : "sm:grid-cols-2",
        )}
      >
        <div class="pb-3 sm:pr-5 sm:pb-0">
          <div class="text-caption text-soft">{currentBudget().reusesLongKV ? "本层新增存储" : "主存储"}</div>
          <div class="mt-1.5 flex flex-wrap items-baseline gap-x-2">
            <span class="font-mono text-display font-semibold tracking-[-0.02em] text-ink tabular-nums">
              {formatBytes(currentBudget().storageBytes)}
            </span>
            <Show
              when={
                !currentBudget().reusesLongKV &&
                !currentBudget().isRecurrent &&
                currentBudget().savingRatio > 1.05
              }
            >
              <span class="font-mono text-caption font-semibold text-status-ok-fg">
                MHA 基线为其 {currentBudget().savingRatio.toFixed(1)} 倍
              </span>
            </Show>
          </div>
          <div class="mt-1 text-caption text-balance text-soft">
            {currentBudget().storageLabel} · {currentBudget().complexityLabel}
          </div>
        </div>

        <Show when={indexNote()}>
          <div class="py-3 sm:px-5 sm:py-0">
            <div class="text-caption text-soft">本层索引打分</div>
            <div class="mt-1.5 font-mono text-display font-semibold tracking-[-0.02em] text-ink tabular-nums">
              {currentBudget().indexerScoredEntries.toLocaleString("en-US")} 项
            </div>
            <div class="mt-1 text-caption text-soft">{indexNote()}</div>
          </div>
        </Show>
        <div class="pt-3 sm:pt-0 sm:pl-5">
          <div class="text-caption text-soft">主注意力读取上限</div>
          <div class="mt-1.5 font-mono text-display font-semibold tracking-[-0.02em] text-ink tabular-nums">
            {currentBudget().isRecurrent
              ? "1 份固定状态"
              : `${currentBudget().mainReadUpperBound.toLocaleString("en-US")} 个位置`}
          </div>
          <div class="mt-1 text-caption text-soft">{readNote()}</div>
        </div>
      </div>
    </>
  )
  return (
    <section class="p-5 max-sm:p-3.5" aria-label="单层显存与访存预算">
      <div class="mb-4 space-y-2.5 border-b border-line-subtle pb-3">
        <h3 class="text-subhead font-semibold text-ink">
          {p.example ? `${p.example.title} · 示例单层` : modelTitle()} · BF16
        </h3>
        <div class="flex flex-wrap items-start gap-2 text-caption">
          <span class="inline-flex min-h-8 items-center gap-1 text-body" aria-live="polite">
            上下文 <b class="font-mono font-semibold text-ink">{p.contextLen.toLocaleString("en-US")}</b>{" "}
            tokens
          </span>
          <div
            role="group"
            aria-label="上下文长度预设"
            class={cn(segmented, "max-w-full flex-wrap max-sm:[&>button]:px-1.5")}
          >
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
          <Disclosure
            label="自定义"
            compact
            class="w-21 text-body sm:flex sm:w-44 sm:gap-2 sm:[&>summary]:shrink-0"
          >
            <input
              type="number"
              inputmode="numeric"
              min={1}
              max={m().context}
              value={p.contextLen}
              aria-label="自定义上下文长度"
              class={cn(inputStyle, "h-8 w-21 px-2 text-right font-mono text-caption")}
              onKeyDown={(e) => {
                if (e.key !== "Enter") return
                e.preventDefault()
                e.currentTarget.closest("details")?.querySelector("summary")?.focus()
              }}
              onChange={(e) => {
                const input = e.currentTarget
                const n = input.valueAsNumber
                const next = Number.isInteger(n) && n >= 1 ? Math.min(n, m().context) : p.contextLen
                input.value = String(next)
                p.onChangeContext(next)
              }}
            />
          </Disclosure>
        </div>
      </div>

      <Show when={p.example} fallback={modelStats()}>
        {(spec) => (
          <div class="mb-4">
            <span class="text-caption text-soft">
              {spec().arch === "delta" ? "递归状态与短卷积历史" : "图中示例的主缓存"}
            </span>
            <div class="mt-1 font-mono text-display font-semibold text-ink">
              {formatBytes(estimateSpecKvBytes(spec(), p.contextLen))}
            </div>
            <Show when={spec().arch !== "delta"}>
              <p class="mt-1 text-caption text-soft">
                {spec().arch === "csa2"
                  ? `源层 L${spec().ownerLayer} 的滑窗与长程 KV，下游层复用长程 KV。`
                  : spec().arch === "csa"
                    ? `最多 ${spec().window} 个本地位置，每 ${spec().ratio} 个位置增加 1 个长程槽。`
                    : spec().arch === "swa"
                      ? `最多保留最近 ${spec().window} 个位置。`
                      : `每个位置 ${spec().archKvPerToken.toLocaleString("en-US")} 个元素。`}
              </p>
            </Show>
          </div>
        )}
      </Show>
      <Show
        when={!currentBudget().isRecurrent}
        fallback={
          <p class="mb-5 text-caption text-body">
            状态大小固定。相同长度下，常规 MHA 缓存随上下文增长至{" "}
            <b class="font-mono text-ink">
              {formatBytes(
                p.example ? p.example.mhaKvPerToken * 2 * p.contextLen : currentBudget().baselineBytes,
              )}
            </b>
            。
          </p>
        }
      >
        <div class="mb-6 space-y-2.5">
          <div class="flex flex-wrap items-center justify-between gap-x-2 text-caption">
            <span class="font-semibold text-ink">主存储随上下文变化</span>
            <span class="font-mono text-soft">
              {p.example ? "参照模型上限" : "模型上限"} {formatContext(m().context)}
            </span>
          </div>
          <div class="grid gap-2">
            <For each={scaleBars()}>
              {(row) => (
                <div class="grid grid-cols-[112px_minmax(0,1fr)_74px] items-center gap-2.5 text-caption">
                  <span class={cn("font-mono", row.active ? "font-semibold text-primary" : "text-soft")}>
                    {row.active && "当前 "}
                    {row.label}
                  </span>
                  <div class="h-2.5 overflow-hidden bg-surface-muted">
                    <div
                      class="h-full min-w-px motion-safe:transition-[width] motion-safe:duration-200 motion-safe:ease-out"
                      style={{
                        width: `${row.width}%`,
                        "background-color": row.active
                          ? "var(--color-primary)"
                          : attentionColor(l().attention),
                        opacity: row.active ? 1 : 0.6,
                      }}
                    />
                  </div>
                  <span class="text-right font-mono text-ink tabular-nums">{formatBytes(row.bytes)}</span>
                </div>
              )}
            </For>
          </div>
        </div>
      </Show>
      <Show when={p.example} fallback={layout()}>
        <Disclosure class="border-t border-line-subtle" label="查看参照模型估算" meta={modelTitle()}>
          {modelStats()}
          {layout()}
        </Disclosure>
      </Show>
    </section>
  )
}
