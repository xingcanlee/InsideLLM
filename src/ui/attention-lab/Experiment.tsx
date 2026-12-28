import { useModal } from "../useModal"
import { createMemo, createSignal, For, Show } from "solid-js"
import { experiment, type Series } from "../../domain/attention-lab/experiment"
import { fmtNum, ROPE_FREQS, TOKEN_WORDS } from "../../domain/attention-lab/math"
import { defaultLabState, type LabLesson, type LabState } from "../../domain/attention-lab/scenes"
import { pressed } from "../../domain/model"
import { Icon } from "../../visuals"
import { Formula } from "../Formula"
import { button, cn, dialogHeader, dialogStyle, iconButton, segmented, segmentedItem } from "../styles"

type Props = { state: LabState; lesson: LabLesson; change: (patch: Partial<LabState>) => void }
function Controls(p: Props) {
  const s = () => p.state
  const scene = () => s().scene
  function choose(
    title: string,
    labels: readonly string[],
    selected: () => number,
    select: (n: number) => void,
  ) {
    return (
      <div class="flex max-w-full flex-wrap items-center gap-2">
        <span class="text-caption text-soft">{title}</span>
        <div role="group" aria-label={title} class={cn(segmented, "max-w-full flex-wrap")}>
          <For each={labels}>
            {(label, i) => (
              <button
                type="button"
                class={cn(segmentedItem, "min-h-8 min-w-8 max-sm:px-1.5")}
                aria-pressed={pressed(selected() === i())}
                onClick={() => select(i())}
              >
                {label}
              </button>
            )}
          </For>
        </div>
      </div>
    )
  }
  const toggle = (label: string, key: "scaled" | "rope" | "coupledRope") => (
    <label class="inline-flex min-h-8 items-center gap-1.5 text-ui">
      <input
        type="checkbox"
        class="size-4 accent-primary"
        checked={s()[key]}
        onChange={(e) => p.change({ [key]: e.currentTarget.checked })}
      />
      {label}
    </label>
  )
  return (
    <div class="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-line pb-4">
      <Show when={!["compression", "csa2"].includes(scene())}>
        {choose(
          scene() === "delta" ? "时间步" : "查询位置",
          TOKEN_WORDS,
          () => s().query,
          (query) => p.change({ query }),
        )}
      </Show>
      <Show when={["dense", "heads", "mla", "dsa", "blocks"].includes(scene())}>
        {choose(
          "查询头",
          ["0", "1"],
          () => s().head,
          (head) => p.change({ head }),
        )}
      </Show>
      <Show when={scene() === "heads"}>
        {choose(
          "KV 头",
          ["2 个独立", "1 个共享"],
          () => +s().sharedKV,
          (i) => p.change({ sharedKV: !!i }),
        )}
      </Show>
      <Show when={scene() === "heads" || scene() === "dense"}>
        {toggle("缩放打分", "scaled")}
        {toggle("RoPE", "rope")}
      </Show>
      <Show when={scene() === "rope"}>
        {choose(
          "键位置",
          TOKEN_WORDS,
          () => s().keyPos,
          (keyPos) => p.change({ keyPos }),
        )}
        {choose(
          "角频率",
          ROPE_FREQS.map(String),
          () => s().freqIdx,
          (freqIdx) => p.change({ freqIdx }),
        )}
      </Show>
      <Show when={scene() === "mla" && !p.lesson.overlays.noPE}>{toggle("耦合旋转反例", "coupledRope")}</Show>
      <Show when={scene() === "delta"}>
        {choose(
          "衰减",
          ["标量", "逐通道"],
          () => +s().channelDecay,
          (i) => p.change({ channelDecay: !!i }),
        )}
      </Show>
      <Show when={scene() === "compression"}>
        {choose(
          "池化",
          ["通道门控", "均值"],
          () => +s().meanPool,
          (i) => p.change({ meanPool: !!i }),
        )}
      </Show>
      <Show when={["compression", "csa2", "swa"].includes(scene())}>
        <label class="flex max-w-full flex-wrap items-center gap-2 text-caption text-body">
          Sink 偏置
          <input
            aria-label="Sink 偏置"
            type="range"
            class="min-h-8 accent-primary"
            min="-4"
            max="6"
            step="0.1"
            value={s().sinkBias}
            onInput={(e) => p.change({ sinkBias: e.currentTarget.valueAsNumber })}
          />
          <span class="w-10 font-mono">{fmtNum(s().sinkBias, 1)}</span>
        </label>
      </Show>
    </div>
  )
}

export function Experiment(p: Props) {
  let dialog!: HTMLDialogElement
  const close = () => p.change({ experiment: false })
  const data = createMemo(() => experiment(p.state, p.lesson))
  // A query or head change can reorder rows, trim columns, or change the selected tokens.
  const [selection, select] = createSignal<{ row: string; key: number | string } | null>(null)
  const selected = createMemo(() => {
    const pick = selection()
    if (!pick) return
    const row = data().rows.find((r) => r.name === pick.row)
    if (!row) return
    const j = typeof pick.key === "number" ? pick.key : row.labels?.indexOf(pick.key)
    const cell = j === undefined ? undefined : row.cells[j]
    if (!cell?.tex) return
    return { name: row.name + " · " + (typeof pick.key === "number" ? "分量 " + j : pick.key), cell }
  })
  function toggle(row: Series, j: number) {
    select(selected()?.cell === row.cells[j] ? null : { row: row.name, key: row.labels?.[j] ?? j })
  }
  const reset = () => {
    const { scene, free, stage, contextLen, kvGroups, decode } = p.state
    p.change({
      ...defaultLabState(scene, p.lesson.m, p.lesson.l, free),
      stage,
      contextLen,
      kvGroups,
      decode,
      experiment: true,
    })
    select(null)
  }
  useModal(() => dialog)
  return (
    <dialog
      ref={dialog}
      aria-label="数值实验"
      class={cn(dialogStyle, "max-h-[94dvh] w-[min(780px,96vw)]")}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target !== dialog) return
        const r = dialog.getBoundingClientRect()
        if (e.clientX < r.left || e.clientX >= r.right || e.clientY < r.top || e.clientY >= r.bottom) close()
      }}
    >
      <div class={cn(dialogHeader, "gap-1.5")}>
        <b class="truncate">
          数值实验 ·{" "}
          {p.state.scene === "dense"
            ? "SDPA"
            : p.state.scene === "rope"
              ? "RoPE"
              : p.state.scene === "heads"
                ? "头分组"
                : p.state.scene === "delta"
                  ? "Delta"
                  : p.lesson.l.attention}
        </b>
        <button type="button" class={cn(button, "ml-auto shrink-0")} onClick={reset}>
          重置
        </button>
        <button class={iconButton} aria-label="关闭数值实验" onClick={close}>
          <Icon name="close" />
        </button>
      </div>
      <div class="scroll-surface max-h-[calc(94dvh-54px)] overflow-y-auto overscroll-contain p-5 max-sm:p-3">
        <p class="mb-3 text-caption text-soft">固定教学样本，独立于显存估算，未加载模型权重。</p>
        <Controls {...p} />
        <p class="my-3 text-ui text-body">{data().note}</p>
        <div data-experiment={p.state.scene} class="divide-y divide-line-subtle">
          <For each={data().rows}>
            {(row) => (
              <div class="flex flex-wrap items-center gap-x-4 gap-y-1 py-2">
                <h4 class="w-32 text-caption font-medium text-body">{row.name}</h4>
                <div
                  class={cn(
                    "grid min-w-0 flex-[1_1_26rem] auto-cols-fr grid-flow-col gap-1.5 max-sm:gap-0.5",
                    row.cells.length === 6 && "max-[370px]:grid-flow-row max-[370px]:grid-cols-3",
                    row.cells.length > 6 && "max-sm:grid-flow-row max-sm:grid-cols-4",
                  )}
                >
                  <For each={row.cells}>
                    {(cell, j) => (
                      <Show
                        when={cell.tex}
                        fallback={
                          <div class="flex min-h-9 flex-col items-center justify-center gap-1 py-1 text-caption">
                            <span class="text-soft">{row.labels?.[j()]}</span>
                            <span class="font-mono text-ink">{fmtNum(cell.v, 2)}</span>
                          </div>
                        }
                      >
                        <button
                          type="button"
                          class="flex min-h-9 flex-col items-center justify-center gap-1 border-b-2 border-transparent px-0.5 py-1 text-caption hover:bg-surface-subtle aria-pressed:border-primary aria-pressed:bg-primary-soft"
                          aria-label={
                            row.name +
                            " " +
                            (row.labels?.[j()] ?? "分量 " + j()) +
                            " " +
                            (row.probabilities ? fmtNum(cell.v * 100, 1) + "%" : fmtNum(cell.v, 2))
                          }
                          aria-pressed={pressed(selected()?.cell === cell)}
                          onClick={() => toggle(row, j())}
                        >
                          <Show when={row.labels?.[j()]}>
                            {(label) => <span class="text-soft">{label()}</span>}
                          </Show>
                          <span class={cn("font-mono", cell.masked ? "text-soft" : "text-ink")}>
                            {row.probabilities ? fmtNum(cell.v * 100, 1) + "%" : fmtNum(cell.v, 2)}
                          </span>
                          <Show when={row.probabilities}>
                            <span class="h-1 w-full bg-surface-muted">
                              <span class="block h-full bg-primary" style={{ width: 100 * cell.v + "%" }} />
                            </span>
                          </Show>
                        </button>
                      </Show>
                    )}
                  </For>
                </div>
              </div>
            )}
          </For>
        </div>
        <p aria-live="polite" class="mt-2 text-ui font-medium text-primary">
          {data().conclusion}
        </p>
        <div
          class="sticky -bottom-3 mt-3 border-t border-line bg-paper py-3 text-caption text-soft"
          aria-live="polite"
        >
          <Show when={selected()} fallback="点击计算结果查看算式。算式中的数值已四舍五入。">
            {(pick) => (
              <>
                <p>
                  {pick().name} · {fmtNum(pick().cell.v, 6)} {pick().cell.masked && " · 因果掩码"}
                </p>
                <Show when={pick().cell.tex}>
                  {(tex) => (
                    <div class="mt-1 scroll-surface overflow-x-auto py-2 text-subhead text-ink">
                      <Formula tex={tex()} />
                    </div>
                  )}
                </Show>
              </>
            )}
          </Show>
        </div>
      </div>
    </dialog>
  )
}
