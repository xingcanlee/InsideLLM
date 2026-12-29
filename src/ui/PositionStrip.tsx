import { createMemo } from "solid-js"
import { slots, windowStart, type Layer, type Model } from "../domain/model"

type StripProps = { m: Model; l: Layer; token: number; path: number }

export function PositionStrip(p: StripProps) {
  const history = () => p.l.ratio > 0 && p.path === 1
  return (
    <>
      {(p.l.attention === "SWA" || p.l.ratio > 0) && !history() ? (
        <WindowStrip size={p.m.window} token={p.token} ring={!p.l.draft} />
      ) : (
        <ReadStrip
          ratio={history() ? p.l.ratio : 0}
          token={p.token}
          budget={p.l.attention === "HCA" || p.l.attention === "MLA" ? 0 : p.m.budget}
        />
      )}
    </>
  )
}

function WindowStrip(p: { size: number; token: number; ring: boolean }) {
  const start = () => windowStart(p.token, p.size)
  const count = () => p.token + 1 - start()
  const write = () => p.token % p.size
  return (
    <div
      class="slots my-3 grid gap-2 text-caption text-body tabular-nums"
      data-count={count()}
      data-limit={count()}
      data-write={p.ring ? write() : undefined}
      data-evicted={start() > 0 ? start() - 1 : undefined}
    >
      <div class="flex flex-wrap justify-between gap-x-3">
        <span>
          可见位置 {start()}
          {start() !== p.token && `–${p.token}`}
        </span>
        <span class="text-primary">
          窗口占用 {count()} / {p.size}
        </span>
      </div>
      <div class="relative h-3 bg-matrix-empty" aria-hidden="true">
        <i class="block h-full min-w-px bg-matrix-window" style={{ width: `${(count() / p.size) * 100}%` }} />
        {p.ring && (
          <span
            class="absolute -inset-y-0.5 w-1 -translate-x-1/2 bg-primary ring-1 ring-paper"
            style={{ left: `clamp(2px, ${((write() + 0.5) / p.size) * 100}%, 100% - 2px)` }}
          />
        )}
      </div>
      <div class="flex flex-wrap justify-between gap-x-3">
        {p.ring && (
          <span class="inline-flex items-center gap-1.5 text-primary">
            <span class="h-3 w-1 bg-primary" aria-hidden="true" />
            环形写入 Slot {write()}
          </span>
        )}
        <span class="text-soft">
          {start() > 0
            ? `位置 ${start() - 1} 移出窗口`
            : count() === p.size
              ? "窗口刚好填满"
              : `剩余 ${p.size - count()} 个空位`}
        </span>
      </div>
    </div>
  )
}

function ReadStrip(p: { token: number; ratio: number; budget: number }) {
  const count = createMemo(() => (p.ratio ? slots(p.token, p.ratio) : p.token + 1))
  const limit = () => (p.budget ? Math.min(count(), p.budget) : count())
  const excess = () => count() - limit()
  return (
    <div
      class="slots my-3 grid gap-2 text-caption text-body tabular-nums"
      data-count={count()}
      data-limit={limit()}
    >
      {count() === 0 ? (
        <>
          <div class="flex flex-wrap justify-between gap-x-3">
            <span>尚无完整的压缩条目</span>
            <span class="text-primary">
              首个压缩条目进度 {p.token + 1} / {p.ratio}
            </span>
          </div>
          <div class="h-3 bg-matrix-empty" aria-hidden="true">
            <i
              class="block h-full min-w-px bg-matrix-window"
              style={{ width: `${((p.token + 1) / p.ratio) * 100}%` }}
            />
          </div>
          <span class="text-soft">还需 {p.ratio - p.token - 1} 个 Token 才能生成首个压缩条目</span>
        </>
      ) : (
        <>
          <div class="flex flex-wrap justify-between gap-x-3">
            <span>
              {p.ratio ? `已完成 ${count()} 条` : `可见 ${count()} 个位置`}
              {count() > 1 && <span class="text-soft">（0–{count() - 1}）</span>}
            </span>
            <span class="text-primary">{p.budget ? `Top-K 上限 ${p.budget}` : "全部参与"}</span>
          </div>
          <div class="flex h-3 bg-matrix-empty" aria-hidden="true">
            <i
              class="min-w-1 bg-matrix-window"
              style={{ width: `${(limit() / Math.max(count(), p.budget)) * 100}%` }}
            />
            {excess() > 0 && <span class="min-w-1 flex-1 border-l-2 border-hit bg-hit-border" />}
          </div>
          {p.budget > 0 && (
            <div class="flex flex-wrap justify-between gap-x-3">
              <span class="text-primary">最多选取 {limit()} 条</span>
              <span class={excess() ? "text-hit-edge" : "text-soft"}>
                {excess() ? `超出上限 ${excess()} 条` : `剩余配额 ${p.budget - count()} 条`}
              </span>
            </div>
          )}
        </>
      )}
    </div>
  )
}
