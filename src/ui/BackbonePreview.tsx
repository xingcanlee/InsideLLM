import type { Layer, Model } from "../domain/model"
import { describeLayer } from "../domain/overview"
import { Formula } from "./Formula"
import { Icon } from "../visuals"
import { button, iconButton } from "./styles"
import { createEffect } from "solid-js"

export type Preview = { l: Layer; node: SVGGElement; pinned: boolean }
export function LayerPreview(p: {
  m: Model
  tip: Preview
  pin: () => void
  hold: () => void
  leave: () => void
  close: () => void
  enter: () => void
}) {
  const { l, node, pinned } = p.tip,
    t = describeLayer(p.m, l)
  let card!: HTMLDivElement
  createEffect(
    () => p.tip,
    () => {
      function position() {
        const b = node.getBoundingClientRect(),
          w = card.offsetWidth,
          h = card.offsetHeight
        // Keep the rest of this row available for direct navigation.
        const row = node.closest("[data-band]")?.getBoundingClientRect()
        const beyond = (row?.right ?? b.right) + 8
        const side = beyond + w <= innerWidth - 8 && beyond - b.right < 60
        const x = side ? beyond : Math.min(innerWidth - w - 8, Math.max(8, b.left + (b.width - w) / 2))
        const y = side
          ? b.top + (b.height - h) / 2
          : b.bottom + h + 16 <= innerHeight
            ? b.bottom + 8
            : b.top - h - 8
        card.style.left = x + "px"
        card.style.top = Math.max(8, Math.min(innerHeight - h - 8, y)) + "px"
      }
      position()
      if (pinned) card.focus({ preventScroll: true })
      const observer = new ResizeObserver(position)
      observer.observe(card)
      window.addEventListener("scroll", position, true)
      return () => {
        observer.disconnect()
        window.removeEventListener("scroll", position, true)
      }
    },
  )
  return (
    <div
      ref={card}
      tabindex={pinned ? -1 : undefined}
      data-preview={t.name}
      role={pinned ? "dialog" : "group"}
      onPointerEnter={p.hold}
      onPointerLeave={p.leave}
      aria-label="层预览"
      class="fixed z-30 scroll-surface max-h-[80dvh] w-[min(264px,92vw)] overflow-auto rounded-xl border border-line bg-white p-3.5 text-xs leading-5 text-body shadow-lg"
    >
      <div class="mb-2 flex items-center justify-between gap-1">
        <strong class="text-[14px] text-ink">
          {t.name} {l.attention}
        </strong>
        <span class="text-primary">{t.secondary || (l.experts ? "MoE" : "Dense")}</span>
        {!pinned && (
          <button class={iconButton} aria-label="固定预览" title="固定预览 (P)" onClick={p.pin}>
            <Icon name="pin" />
          </button>
        )}
        {pinned && (
          <button
            class={iconButton}
            onClick={() => {
              node.focus({ preventScroll: true })
              p.close()
            }}
            aria-label="关闭预览"
          >
            <Icon name="close" />
          </button>
        )}
      </div>
      {l.ple && <p>PLE 哈希嵌入与短卷积</p>}
      {t.details
        .filter((line) => line && !(t.sharing.kind === "复用" && line.startsWith("KV")))
        .map((line) => (
          <p>{line}</p>
        ))}
      <div class="mt-2 flex justify-between border-t border-line pt-2">
        <span>FFN</span>
        <Formula tex={`${p.m.dim} \\to ${l.intermediate} \\to ${p.m.dim}`} />
      </div>
      {p.m.streams > 1 && (
        <div class="flex justify-between">
          <span>{p.m.gated ? "Gated residual" : "mHC"}</span>
          {p.m.streams} 路残差流
        </div>
      )}
      {l.attention === "GQA" && (
        <div class="flex justify-between">
          <span>Q / K 归一化</span>
          {p.m.qkNorm === "none" ? "无" : p.m.qkNorm === "layer" ? "跨头" : "逐头"}
        </div>
      )}
      {pinned && (
        <button class={button + " mt-2 w-full text-primary"} onClick={p.enter}>
          进入{l.draft ? "阶段" : "层"}结构图
        </button>
      )}
    </div>
  )
}
