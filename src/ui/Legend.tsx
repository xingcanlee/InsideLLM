import { attentionSink } from "../domain/mechanisms/terms"
import { moeName, residualName } from "../domain/model"
import { For } from "solid-js"
import type { View } from "../controller"
import type { Model } from "../domain/model"
import { terms, describeLayer } from "../domain/overview"
import { CacheGlyph, AttentionGlyph, FeedForwardGlyph, ResidualGlyph } from "./LayerGlyphs"
import { cn, dialogHeader, dialogStyle, iconButton } from "./styles"
import { accentColor } from "./tokens"
import { Icon } from "../visuals"

function LegendGlyph(p: { name: string; m: Model }) {
  const a = p.m.layers.find((l) => l.attention === p.name)?.attention
  const layer = p.m.layers.find((l) =>
    p.name === "MoE" || p.name === "LatentMoE" ? l.experts : p.name === "Dense" && !l.experts,
  )
  if (
    p.name !== "复用 KV+Top-K" &&
    !a &&
    !layer &&
    !["iHC", "mHC", "AttnRes", "Residual", "Gated residual"].includes(p.name)
  ) {
    const color =
      p.name === "d"
        ? "var(--color-soft)"
        : p.name === "Markov"
          ? "var(--color-mech-draft)"
          : accentColor(p.name)
    return <i aria-hidden="true" class="size-2 shrink-0 rounded-[2px]" style={{ background: color }} />
  }
  return (
    <svg width="20" height="14" viewBox="0 0 28 16" aria-hidden="true">
      {a === "CSA2" || p.name === "复用 KV+Top-K" ? (
        <CacheGlyph ratio={1} reuse={p.name === "复用 KV+Top-K"} />
      ) : a ? (
        <AttentionGlyph kind={a} />
      ) : layer ? (
        <FeedForwardGlyph m={p.m} l={layer} />
      ) : (
        <g transform="translate(0 8)">
          <ResidualGlyph m={p.m} width={26} />
        </g>
      )}
    </svg>
  )
}
export function Legend(p: View) {
  const m = p.ctx.m
  const kinds = [...new Set(m.layers.map((l) => l.attention))]
  const available = new Set(m.layers.flatMap((l) => describeLayer(m, l).tags))
  const names = [
    ...kinds,
    ...[
      "计算 KV",
      "计算 Top-K",
      "生成候选池",
      "重算 Top-K",
      "复用 KV",
      "复用 KV+Top-K",
      "复用 Top-K",
      "PLE",
      "Hash",
      "Loop",
    ].filter((t) => available.has(t)),
    ...(m.memory ? ["Engram"] : []),
    ...(m.layers.some((l) => l.experts) ? [moeName(m)] : []),
    ...(m.layers.some((l) => !l.experts) ? ["Dense"] : []),
    residualName(m),
    ...(m.spark ? ["DSpark"] : []),
  ]
  let dialog!: HTMLDialogElement
  return (
    <div class="legend relative flex shrink-0 items-center justify-center gap-2 border-t border-line bg-paper px-2 py-1.5 text-caption text-body">
      <div class="flex min-w-0 flex-wrap items-center justify-center gap-x-1.5 gap-y-1 max-sm:gap-x-1">
        <For each={names}>
          {(name) => (
            <button
              class="flex items-center gap-1 rounded-md px-1.5 py-1 font-medium whitespace-nowrap text-body hover:bg-surface-hover hover:text-ink aria-pressed:bg-primary-soft aria-pressed:text-primary"
              title={terms[name]}
              aria-label={name}
              aria-pressed={p.c.highlight() === name ? "true" : "false"}
              onClick={() => p.c.setHighlight(p.c.highlight() === name ? "全部" : name)}
            >
              <LegendGlyph name={name} m={m} />
              {name}
            </button>
          )}
        </For>
        <button
          class="rounded-md px-2 py-1 font-medium text-primary enabled:bg-primary-soft enabled:hover:bg-primary-soft/80"
          disabled={p.c.highlight() === "全部"}
          title={p.c.highlight() === "全部" ? "清除筛选" : "清除筛选 · " + p.c.highlight()}
          onClick={() => p.c.setHighlight("全部")}
        >
          清除
        </button>
      </div>
      <button
        class="shrink-0 rounded-md px-2 py-1 font-medium text-primary hover:bg-primary-soft"
        aria-haspopup="dialog"
        onClick={() => dialog.showModal()}
      >
        术语
      </button>
      <dialog
        ref={dialog}
        aria-label="图例与术语"
        class={cn(
          dialogStyle,
          "scroll-surface max-h-[86dvh] w-[min(540px,94vw)] scroll-stable overflow-y-auto text-ui",
        )}
      >
        <div class={cn(dialogHeader, "sticky top-0 z-10 justify-between bg-paper")}>
          <b>图例与术语</b>
          <button class={iconButton} aria-label="关闭术语" onClick={() => dialog.close()}>
            <Icon name="close" />
          </button>
        </div>
        <div class="px-5 py-3.5 max-sm:px-3.5">
          {m.spec.visionLayers && (
            <p class="mb-3 rounded-lg border border-line bg-surface-subtle px-3 py-2 text-caption text-body">
              仅展示文本主干，未展开 {m.spec.visionLayers} 层视觉编码器。
            </p>
          )}
          <div class="divide-y divide-line-subtle">
            {[
              "d",
              ...(m.flash ? ["CED"] : []),
              ...names,
              ...(m.flash || m.hy4 ? [attentionSink] : []),
              ...(m.spark ? ["Markov"] : []),
            ].map((t) => (
              <div class="grid grid-cols-[136px_1fr] items-baseline gap-3 py-2.5 max-sm:grid-cols-[112px_1fr] max-sm:gap-2">
                <span class="inline-flex items-center gap-2 font-semibold text-ink">
                  <span class="inline-flex w-5 shrink-0 items-center justify-center self-center">
                    <LegendGlyph name={t} m={m} />
                  </span>
                  <span class="min-w-0 break-words">{t}</span>
                </span>
                <span class="text-ui text-body">{terms[t]}</span>
              </div>
            ))}
          </div>
        </div>
      </dialog>
    </div>
  )
}
