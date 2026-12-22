import { pressed, range, tracks, type Layer, type Model } from "./domain/model"
import { paths, type StepId } from "./domain/steps"
import { Repeat } from "solid-js"

export function Icon(p: {
  name: "play" | "pause" | "next" | "back" | "reset" | "expand" | "close" | "arrow" | "link"
}) {
  const paths = {
    play: "M7 4L20 12L7 20Z",
    pause: "M8 5V19M16 5V19",
    next: "M9 5L16 12L9 19",
    back: "M15 5L8 12L15 19",
    reset: "M3 10A9 9 0 1 1 5 18M3 4V10H9",
    expand: "M4 10V4H10M14 4H20V10M20 14V20H14M10 20H4V14",
    close: "M5 5L19 19M19 5L5 19",
    arrow: "M3 12H21M15 6L21 12L15 18",
    link: "M5 19L19 5M7 5H19V17",
  }
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill={p.name === "play" ? "currentColor" : "none"}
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

export function HashBank(p: Choice & { sample: number }) {
  return (
    <div class="hashBank">
      {range(3).map((i) => (
        <button type="button" aria-pressed={pressed(i === p.value)} onClick={() => p.pick(i)}>
          <span>{i + 2}-gram</span>
          {range(8).map((h) => (
            <i style={{ opacity: String(0.35 + ((h * 7 + i * 5 + p.sample * 3) % 9) / 14) }} />
          ))}
        </button>
      ))}
    </div>
  )
}

export function Column(p: Choice) {
  return (
    <div class="comb" role="group" aria-label="选择输出流">
      {tracks.map((i) => (
        <button title={`输出流 ${i}`} aria-pressed={pressed(i === p.value)} onClick={() => p.pick(i)}>
          {tracks.map(() => (
            <i />
          ))}
        </button>
      ))}
    </div>
  )
}

export function Bundle(p: { stream: number; off?: boolean }) {
  return (
    <svg viewBox="0 0 156 75" class="bundle" aria-label="共享 V 向四条流注入">
      <rect x="1" y="24" width="32" height="26" rx="5" fill="var(--wash)" stroke="currentColor" />
      <text x="17" y="41" fill="currentColor" text-anchor="middle">
        V
      </text>
      {tracks.map((i) => (
        <g opacity={!p.off && i === p.stream ? 1 : 0.47}>
          <path
            d={`M33 37C65 37 58 ${10 + i * 18} 93 ${10 + i * 18}H150`}
            fill="none"
            stroke="currentColor"
            stroke-width={p.stream === i ? 2 : 1.3}
          />
          <circle cx="96" cy={10 + i * 18} r="7" stroke="currentColor" fill="#fff" />
          <text x="96" y={14 + i * 18} text-anchor="middle" fill="currentColor">
            {p.off ? "0" : "σ"}
          </text>
          <path d={`M145 ${6 + i * 18}l7 4-7 4`} fill="currentColor" />
        </g>
      ))}
    </svg>
  )
}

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
    <div class="miniFlows">
      {[1, 4].map((start) => (
        <div class="mini">
          <svg viewBox="0 0 214 78" preserveAspectRatio="none" aria-hidden="true">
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
              class={i === 1 ? (start === 1 ? "csa" : "moe") : "mhc"}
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
    <div class="attMaps">
      {paths(p.m, p.l).map((name, i) => (
        <button aria-pressed={pressed(i === p.kind)} onClick={() => p.choose(i)}>
          <svg viewBox="0 0 141 72" aria-hidden="true">
            {range(8).map((r) =>
              range(16).map((c) => {
                const chosen = () => r === 4 + p.sample
                const visible = () => {
                  const a = p.l.attention
                  if (a === "GDN")
                    return i === 0 ? c <= r + 8 && c > r + 8 - p.m.linear!.kernel : (c * 7 + r * 3) % 11 < 6
                  if (a === "GQA")
                    return i === 0
                      ? c <= r + 8
                      : Math.floor((c * p.m.kvHeads) / 16) === Math.floor((r * p.m.kvHeads) / 8)
                  if (a === "DSA" && i === 0) return c < 12
                  if (p.l.draft) return true
                  if (i === 0) return c <= r + 8 && c > r + 3
                  return c <= r + 8 && (a === "HCA" || (r * 11 + c * 7) % 13 < 4)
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
                          ? "var(--hit)"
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
              stroke="var(--hit-edge)"
            />
          </svg>
          <span>{name}</span>
        </button>
      ))}
    </div>
  )
}

export function ExpertGrid(p: Choice & { count: number; ids: number[] }) {
  const cols = p.count === 384 ? 32 : 16
  return (
    <div
      class={cols === 16 ? "experts compact" : "experts"}
      style={{ "--cols": cols }}
      role="group"
      aria-label={p.count + " 个路由专家"}
    >
      <Repeat count={p.count}>
        {(i) => (
          <button
            tabindex={p.value === i || (p.value === p.count && i === 0) ? 0 : -1}
            title={`Expert ${i}`}
            aria-label={`专家 ${i}`}
            class={`${p.ids.includes(i) ? "routed" : ""} ${p.value === i ? "chosen" : ""}`}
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
    <div class="weights">
      {["gate", "up", "down"].map((name) => (
        <div>
          <i />
          <span>{name}</span>
        </div>
      ))}
    </div>
  )
}

export function Positions(p: { sample: number; history: boolean; start: number; end: number }) {
  return (
    <div class="slots">
      {range(16).map((i) => (
        <i class={!p.history || (i * 7 + p.sample * 3) % 13 < 4 ? "lit" : ""} />
      ))}
      <span>{p.start}</span>
      <span>{p.end}</span>
    </div>
  )
}
