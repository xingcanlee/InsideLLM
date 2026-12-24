import { latentWidth, residualName, moeName, expertWidth, type Layer, type Model } from "../domain/model"
import { describeLayer } from "../domain/overview"

import { Icon } from "../visuals"
import { button, iconButton } from "./styles"
import { badgeStyle } from "./tokens"
import { createEffect } from "solid-js"

export type Preview = { l: Layer; node: SVGGElement; pinned: boolean }
export function LayerPreview(p: {
  m: Model
  tip: Preview
  comparing?: boolean
  pin?: () => void
  hold?: () => void
  leave?: () => void
  close?: () => void
  enter?: () => void
}) {
  const { l, node, pinned } = p.tip,
    t = describeLayer(p.m, l)
  let card!: HTMLDivElement
  createEffect(
    () => p.tip,
    () => {
      const anchor = node.getBoundingClientRect()
      function position() {
        const b = pinned ? anchor : node.getBoundingClientRect(),
          w = card.offsetWidth,
          h = card.offsetHeight
        const row = node.closest("[data-band]")?.getBoundingClientRect()
        const beyond = (row?.right ?? b.right) + 8
        const center = b.left + (b.width - w) / 2
        const middle = b.top + (b.height - h) / 2
        const reference = p.comparing
          ? card.parentElement?.querySelector('[data-preview][role="dialog"]')?.getBoundingClientRect()
          : null
        // Prefer the empty margin before the layer grid for the persistent card.
        const margin = (row?.left ?? 0) - w - 10
        const options = [
          ...(pinned && margin >= 8 ? [[margin, Math.max(b.top + 8, middle)]] : []),
          ...(beyond + w <= innerWidth - 8 && beyond - b.right < 60 ? [[beyond, middle]] : []),
          ...(!pinned && margin >= 8 && b.left - (row?.left ?? b.left) < 60 ? [[margin, middle]] : []),
          [b.right + 8, middle],
          [b.left - w - 8, middle],
          [center, b.top - h - 8],
          [center, b.bottom + 8],
          ...(reference
            ? [
                [reference.right + 8, b.top - h - 8],
                [reference.right + 8, b.bottom + 8],
                [reference.left - w - 8, middle],
                [reference.right + 8, middle],
                [center, reference.top - h - 8],
                [center, reference.bottom + 8],
              ]
            : []),
        ]
        const fits = (x: number, y: number, r: DOMRect) =>
          x + w + 4 <= r.left || x >= r.right + 4 || y + h + 4 <= r.top || y >= r.bottom + 4
        const candidates = options.map(([x, y]) => [
          Math.max(8, Math.min(innerWidth - w - 8, x)),
          Math.max(8, Math.min(innerHeight - h - 8, y)),
        ])
        const [x, y] =
          candidates.find(([x, y]) => fits(x, y, b) && (!reference || fits(x, y, reference))) ??
          candidates.find(([x, y]) => !reference || fits(x, y, reference)) ??
          candidates[0]
        card.style.left = x + "px"
        card.style.top = y + "px"
      }
      position()
      if (pinned) card.focus({ preventScroll: true })
      const observer = new ResizeObserver(position)
      observer.observe(card)
      if (!pinned) window.addEventListener("scroll", position, true)
      return () => {
        observer.disconnect()
        window.removeEventListener("scroll", position, true)
      }
    },
  )
  const secondary = t.secondary || (l.experts ? moeName(p.m) : "Dense")
  const pill = badgeStyle(secondary)
  return (
    <div
      ref={card}
      tabindex={pinned ? -1 : undefined}
      data-preview={t.name}
      role={pinned ? "dialog" : "group"}
      onPointerEnter={p.hold}
      onPointerLeave={p.leave}
      aria-label={pinned ? "固定层预览" : "层预览"}
      class="fixed z-50 scroll-surface max-h-[80dvh] w-[min(264px,92vw)] overflow-auto rounded-xl border border-line bg-paper/95 p-3.5 text-caption leading-5 text-body shadow-lg backdrop-blur-md"
    >
      <div class="mb-2 flex items-center justify-between gap-1.5">
        <strong class="text-prose font-semibold text-ink">
          {t.name} {l.attention}
        </strong>
        <span
          class="rounded-md border px-1.5 py-0.5 text-[11px] leading-tight font-medium"
          style={{ color: pill.color, background: pill.bg, "border-color": pill.border }}
        >
          {secondary}
        </span>
        {!pinned && (
          <button
            class={iconButton}
            aria-label={p.comparing ? "替换固定预览" : "固定预览"}
            title={p.comparing ? "替换固定预览 (P)" : "固定预览 (P)"}
            onClick={p.pin}
          >
            <Icon name="pin" />
          </button>
        )}
        {pinned && (
          <button
            class={iconButton}
            onClick={() => {
              node.focus({ preventScroll: true })
              p.close?.()
            }}
            aria-label="关闭预览"
          >
            <Icon name="close" />
          </button>
        )}
      </div>
      {l.ple && <p>PLE 哈希嵌入与短卷积</p>}
      {t.details.map((line) => (
        <p>{line}</p>
      ))}
      <div class="mt-2 flex justify-between border-t border-line pt-2">
        <span>{latentWidth(p.m) && l.experts ? "路由专家" : "FFN"}</span>
        <span>
          {expertWidth(p.m, l)} → {l.intermediate} → {expertWidth(p.m, l)}
        </span>
      </div>
      {p.m.streams > 1 && (
        <div class="flex justify-between">
          <span>{residualName(p.m)}</span>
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
        <button class={button + " mt-2.5 w-full text-primary"} onClick={p.enter}>
          进入{l.draft ? "阶段" : "层"}图
        </button>
      )}
    </div>
  )
}
