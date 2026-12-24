import { moeName, residualName } from "../domain/model"
import { For } from "solid-js"
import type { View } from "../controller"
import type { Model } from "../domain/model"
import { terms, describeLayer } from "../domain/overview"
import { accents, CacheGlyph, AttentionGlyph, FeedForwardGlyph, ResidualGlyph } from "./LayerGlyphs"
import { cn, dialogHeader, dialogStyle, iconButton } from "./styles"
import { Icon } from "../visuals"

function LegendGlyph(p: { name: string; m: Model }) {
  const a = p.m.layers.find((l) => l.attention === p.name)?.attention
  const layer = p.m.layers.find((l) =>
    p.name === "MoE" || p.name === "LatentMoE" ? l.experts : p.name === "Dense" && !l.experts,
  )
  if (
    p.name !== "全复用" &&
    !a &&
    !layer &&
    !["iHC", "mHC", "AttnRes", "Residual", "Gated residual"].includes(p.name)
  )
    return <i aria-hidden="true" class="size-2 rounded-[2px]" style={{ background: accents[p.name] }} />
  return (
    <svg width="20" height="14" viewBox="0 0 28 16" aria-hidden="true">
      {a === "CSA2" || p.name === "全复用" ? (
        <CacheGlyph ratio={1} reuse={p.name === "全复用"} />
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
      "全复用",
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
    <div class="legend relative flex shrink-0 items-center justify-center gap-3 border-t border-line bg-white px-2 py-1.5 text-xs text-body max-sm:gap-x-2 max-sm:text-[11px]">
      <div class="flex min-w-0 flex-wrap items-center justify-center gap-x-3 gap-y-1 max-sm:gap-x-2">
        <For each={names}>
          {(name) => (
            <button
              class="flex items-center gap-1 rounded px-1 py-1 font-medium hover:bg-slate-100 aria-pressed:bg-blue-50 aria-pressed:text-primary"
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
          class="rounded px-2 py-1 text-primary enabled:bg-blue-50"
          disabled={p.c.highlight() === "全部"}
          title={p.c.highlight() === "全部" ? "清除筛选" : "清除筛选 · " + p.c.highlight()}
          onClick={() => p.c.setHighlight("全部")}
        >
          清除
        </button>
      </div>
      <button
        class="shrink-0 rounded px-2 py-1 text-primary hover:bg-blue-50"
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
          "scroll-surface max-h-[86dvh] w-[min(520px,94vw)] scroll-stable overflow-y-auto text-[13px]",
        )}
      >
        <div class={cn(dialogHeader, "sticky top-0 z-10 justify-between bg-white")}>
          <b>图例与术语</b>
          <button class={iconButton} aria-label="关闭术语" onClick={() => dialog.close()}>
            <Icon name="close" />
          </button>
        </div>
        <div class="px-4 py-3">
          {m.checkpoint && (
            <p class="mb-2 text-soft">仅展示文本主干，未展开 {m.checkpoint.visionLayers} 层视觉编码器。</p>
          )}
          {["d", ...names, ...(m.spark ? ["Markov"] : [])].map((t) => (
            <div class="grid grid-cols-[106px_1fr] py-1 leading-5">
              <b>{t}</b>
              <span>{terms[t]}</span>
            </div>
          ))}
        </div>
      </dialog>
    </div>
  )
}
