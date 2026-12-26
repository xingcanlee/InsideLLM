import { cn, toggle } from "./ui/styles"
import { pressed, range, type Layer, type Model } from "./domain/model"
import { paths, type StepId } from "./domain/steps"
import { clsx } from "clsx"
import { Repeat } from "solid-js"

export function Icon(p: {
  name:
    | "map"
    | "plus"
    | "minus"
    | "next"
    | "back"
    | "reset"
    | "expand"
    | "close"
    | "arrow"
    | "link"
    | "collapse"
    | "graph"
    | "pin"
    | "sun"
    | "moon"
    | "search"
    | "play"
    | "pause"
    | "chevronDown"
    | "layers"
    | "sliders"
    | "formula"
    | "unlock"
}) {
  const paths = {
    map: "M3 3H10V10H3ZM14 3H21V10H14ZM3 14H10V21H3ZM14 14H21V21H14Z",
    plus: "M5 12H19M12 5V19",
    minus: "M5 12H19",
    next: "M9 5L16 12L9 19",
    back: "M15 5L8 12L15 19",
    reset: "M3 10A9 9 0 1 1 5 18M3 4V10H9",
    pin: "M14 3L21 10L17 11L13 16L8 11L13 7ZM10 14L4 20",
    graph: "M9 3H15V8H9ZM3 16H9V21H3ZM15 16H21V21H15ZM12 8V12M6 16V12H18V16",
    collapse: "M4 10H10V4M14 4V10H20M20 14H14V20M10 20V14H4",
    expand: "M4 10V4H10M14 4H20V10M20 14V20H14M10 20H4V14",
    close: "M5 5L19 19M19 5L5 19",
    arrow: "M3 12H21M15 6L21 12L15 18",
    link: "M5 19L19 5M7 5H19V17",
    sun: "M12 8A4 4 0 1 0 12 16A4 4 0 1 0 12 8ZM12 2V4M12 20V22M4.93 4.93L6.34 6.34M17.66 17.66L19.07 19.07M2 12H4M20 12H22M6.34 17.66L4.93 19.07M19.07 4.93L17.66 6.34",
    moon: "M21 12.79A9 9 0 1 1 11.21 3A7 7 0 0 0 21 12.79Z",
    search: "M11 4A7 7 0 1 0 11 18A7 7 0 1 0 11 4ZM20 20L16.2 16.2",
    play: "M7 4L19 12L7 20Z",
    pause: "M7 5H10V19H7ZM14 5H17V19H14Z",
    chevronDown: "M6 9L12 15L18 9",
    layers: "M12 3L3 8L12 13L21 8ZM3 12.5L12 17.5L21 12.5M3 17L12 22L21 17",
    sliders: "M4 6H20M4 12H20M4 18H20M9 4V8M15 10V14M10 16V20",
    formula: "M18 5H7L13 12L7 19H18",
    unlock: "M8 11V7A4 4 0 0 1 15.6 5.4M5 11H19V20H5ZM12 14.5V16.5",
  }
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-width="2"
      stroke-linejoin="round"
      stroke-linecap="round"
      aria-hidden="true"
    >
      <path d={paths[p.name]} />
    </svg>
  )
}

type Choice = { value: number; pick: (i: number) => void }

export function MiniFlow(p: {
  step: StepId
  stream: number
  go: (step: StepId) => void
  m: Model
  l: Layer
}) {
  const ids: StepId[] = ["memory", "read", "attn", "inject", "mix", "ffn", "write"]
  const multi = p.m.streams > 1
  return (
    <div class="flex w-full gap-0.5">
      {[1, 4].map((start) => (
        <div class="mini relative flex h-[74px] w-1/2 items-start justify-around max-sm:h-15 [&>svg]:pointer-events-none [&>svg]:absolute [&>svg]:size-full">
          <svg class="text-wire" viewBox="0 0 214 78" preserveAspectRatio="none" aria-hidden="true">
            {range(p.m.streams).map((i) => (
              <g
                fill="none"
                stroke="currentColor"
                stroke-width={p.stream === i ? 1.8 : 1.1}
                opacity={p.stream === i ? 1 : 0.5}
              >
                <path
                  d={`M0 ${52 + i * 6}H214M3 ${52 + i * 6}Q${17 + i * 4} ${52 + i * 6} ${20 + i * 5} 25M${179 + i * 5} 25Q${178 + i * 4} ${52 + i * 6} 210 ${52 + i * 6}`}
                />
              </g>
            ))}
            <path d="M25 17H189" stroke="currentColor" />
          </svg>
          {[start, start + 1, start + 2].map((s, i) => (
            <button
              class={cn(
                toggle,
                "relative mt-1 bg-wash px-[3%] aria-pressed:bg-accent aria-pressed:text-primary-fg max-sm:px-0.5 max-sm:text-[10px]",
                i === 1 ? (start === 1 ? "csa" : "moe") : "mhc",
              )}
              aria-label={`${start === 1 ? "注意力" : "专家"}${["读出", "子层", "写回"][i]}`}
              aria-pressed={pressed(p.step === ids[s])}
              onClick={() => p.go(ids[s])}
            >
              {i === 1
                ? start === 1
                  ? p.l.attention
                  : p.l.experts
                    ? "MoE"
                    : "FFN"
                : i === 0
                  ? multi
                    ? "mix"
                    : "norm"
                  : multi
                    ? "inject"
                    : "add"}
            </button>
          ))}
        </div>
      ))}
    </div>
  )
}

export function AttentionGrid(p: {
  sample: number
  kind: number
  choose: (kind: number) => void
  m: Model
  l: Layer
}) {
  return (
    <div class="attMaps flex w-[54%] gap-3 [--blank:var(--color-matrix-empty)] [--window:var(--color-matrix-window)] max-sm:gap-1 max-[521px]:w-full">
      {paths(p.m, p.l).map((name, i) => (
        <button
          class="grid w-1/2 justify-items-center gap-1 rounded-lg border border-transparent px-1.5 py-1.5 text-caption font-medium text-body hover:border-line-strong hover:bg-surface-hover aria-pressed:border-primary-border aria-pressed:bg-primary-soft aria-pressed:text-ink"
          aria-pressed={pressed(i === p.kind)}
          onClick={() => p.choose(i)}
        >
          <svg class="max-h-[70px] w-full" viewBox="0 0 141 72" aria-hidden="true">
            {range(8).map((r) =>
              range(16).map((c) => {
                const chosen = () => r === 4 + p.sample
                const visible = () => {
                  const a = p.l.attention
                  if (a === "MLA") return i === 0 ? c < 12 : c <= r + 8
                  if (a === "GDN" || a === "KDA")
                    return i === 0 ? c <= r + 8 && c > r + 8 - p.m.linear!.kernel : (c * 7 + r * 3) % 11 < 6
                  return i === 0 ? c < 12 : c <= r + 8 && (r * 11 + c * 7) % 13 < 4
                }
                return (
                  <rect
                    x={c * 8.75 + 1}
                    y={r * 8.75 + 1}
                    width="7.4"
                    height="7.4"
                    rx="1.2"
                    fill={
                      !visible()
                        ? "var(--blank)"
                        : chosen()
                          ? "var(--color-hit)"
                          : i
                            ? "var(--mark)"
                            : "var(--window)"
                    }
                  />
                )
              }),
            )}
            <rect
              x=".5"
              y={0.5 + (4 + p.sample) * 8.75}
              width="140"
              height="8.8"
              rx="2"
              fill="none"
              stroke="var(--color-hit-edge)"
            />
          </svg>
          <span>{name}</span>
        </button>
      ))}
    </div>
  )
}

export function ExpertGrid(p: Choice & { count: number; ids: number[] }) {
  const cols = p.count >= 384 ? 32 : 16
  return (
    <div
      class={cn(
        "experts grid flex-1 grid-cols-[repeat(var(--cols),minmax(0,1fr))] gap-[1.5px] max-sm:gap-px",
        cols === 16 ? "max-w-[230px]" : "max-w-[285px]",
      )}
      style={{ "--cols": cols }}
      role="group"
      aria-label={p.count + " 个路由专家"}
    >
      <Repeat count={p.count}>
        {(i) => (
          <button
            tabindex={p.value === i || (p.value >= p.count && i === 0) ? 0 : -1}
            title={`Expert ${i}`}
            aria-label={`专家 ${i}`}
            class={clsx(
              "rounded-[1px] hover:z-10 hover:ring-1 hover:ring-accent focus-visible:z-20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary",
              cols === 16 ? "h-[5px]" : "h-[clamp(5px,0.49vw,6.8px)]",
              p.ids.includes(i) ? "routed bg-hit" : "bg-expert-idle shadow-[inset_0_0_0_0.55px_var(--pale)]",
              p.value === i && "chosen z-10 ring-2 ring-accent ring-offset-1 ring-offset-paper",
            )}
            onClick={() => p.pick(i)}
            onKeyDown={(e) => {
              const delta = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[e.key]
              if (!delta) return
              e.preventDefault()
              const next = Math.min(p.count - 1, Math.max(0, i + delta))
              p.pick(next)
              const neighbor = e.currentTarget.parentElement?.children[next] as HTMLButtonElement
              neighbor.focus()
            }}
          />
        )}
      </Repeat>
    </div>
  )
}

export function Projections() {
  return (
    <div class="weights mb-1.5 flex items-end justify-center gap-[10%] max-xl:gap-1.5 max-sm:gap-1">
      {["gate", "up", "down"].map((name) => (
        <div class="grid justify-items-center gap-1.5">
          <i
            class={cn(
              "block border border-mark",
              name === "down"
                ? "h-11 w-5 max-xl:h-8 max-xl:w-4 max-sm:h-7 max-sm:w-3"
                : "h-5 w-11 max-xl:h-4 max-xl:w-8 max-sm:h-3 max-sm:w-7",
            )}
          />
          <span class="text-caption text-soft">{name}</span>
        </div>
      ))}
    </div>
  )
}

export function Positions(p: { sample: number; history: boolean; start: number; end: number }) {
  return (
    <div class="slots my-4 grid grid-cols-[repeat(16,1fr)] gap-0.5 font-mono text-caption text-soft [&>i]:h-[22px] [&>i]:rounded-xs [&>span]:col-span-8 [&>span:last-child]:text-right">
      {range(16).map((i) => (
        <i class={!p.history || (i * 7 + p.sample * 3) % 13 < 4 ? "lit bg-mark" : "bg-matrix-empty"} />
      ))}
      <span>{p.start}</span>
      <span>{p.end}</span>
    </div>
  )
}
