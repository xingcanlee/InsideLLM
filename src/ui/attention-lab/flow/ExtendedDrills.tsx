import { For, Match, Show, Switch, createSignal } from "solid-js"
import { pressed } from "../../../domain/model"
import { DiagramCanvas } from "../../DiagramCanvas"
import { cn, segmented, segmentedItem } from "../../styles"
import {
  FlowDefs,
  FlowWire,
  ModuleBox,
  OpCircle,
  SvgMath,
  VectorBar,
  svgTextStyle,
  tonePale,
  toneStroke,
  toneWash,
} from "./FlowPrimitives"
import type { ArchSpec, DrillId } from "./spec"

/** 6. RoPE Geometry Drill-Down (only 2 calm controls: shift m & relative gap Δ — zero button overload!) */
function RoPEGeomDrill(p: { spec: ArchSpec; fullscreen?: boolean }) {
  const [shift, setShift] = createSignal(0)
  const [gap, setGap] = createSignal(2)

  const theta = 0.42
  const baseQ = 0.35
  const baseK = 0.85
  const m = () => shift()
  const n = () => shift() + gap()
  const angQ = () => baseQ + m() * theta
  const angK = () => baseK + n() * theta
  const dotVal = () => Math.cos(angK() - angQ())

  const polar = (cx: number, cy: number, r: number, a: number) => ({
    x: cx + Math.cos(a) * r,
    y: cy - Math.sin(a) * r,
  })

  const arcPath = (cx: number, cy: number, r: number, a1: number, a2: number) => {
    const p1 = polar(cx, cy, r, a1)
    const p2 = polar(cx, cy, r, a2)
    const large = Math.abs(a2 - a1) > Math.PI ? 1 : 0
    return `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} A ${r} ${r} 0 ${large} 0 ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`
  }

  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 flex-wrap items-center justify-center gap-4 border-b border-line-subtle bg-paper px-4 py-2">
        <div class="flex items-center gap-2 text-caption text-soft">
          <span>同步平移位置</span>
          <div
            class={cn(segmented, "max-w-full max-sm:[&>button]:px-1.5")}
            role="group"
            aria-label="同步平移 Token 位置"
          >
            {[0, 1, 2, 3].map((sIdx) => (
              <button
                type="button"
                class={cn(segmentedItem, "px-2.5")}
                aria-pressed={pressed(shift() === sIdx)}
                onClick={() => setShift(sIdx)}
              >
                ({sIdx}, {sIdx + gap()})
              </button>
            ))}
          </div>
        </div>

        <div class="flex items-center gap-2 text-caption text-soft">
          <span>相对间距</span>
          <div
            class={cn(segmented, "max-w-full max-sm:[&>button]:px-1.5")}
            role="group"
            aria-label="切换相对距离"
          >
            {[1, 2, 3].map((d) => (
              <button
                type="button"
                class={cn(segmentedItem, "px-2.5")}
                aria-pressed={pressed(gap() === d)}
                onClick={() => setGap(d)}
              >
                间距 {d}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1060}
          height={400}
          label="RoPE 二维旋转几何与相对位置不变性"
          viewKey="drill-rope-geom"
          padding={16}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />

          {/* Circle 1: Query R_m q */}
          <g>
            <rect
              x={44}
              y={32}
              width={296}
              height={264}
              rx={14}
              fill="var(--color-paper)"
              stroke="var(--color-line)"
            />
            <text
              x={192}
              y={58}
              text-anchor="middle"
              fill={toneStroke("blue")}
              style={svgTextStyle(12.5, 700)}
            >
              Query 旋转 · 位置 m = {m()}
            </text>
            <circle cx={192} cy={166} r={76} fill="var(--color-surface-subtle)" stroke="var(--color-line)" />
            <line
              x1={108}
              y1={166}
              x2={276}
              y2={166}
              stroke="var(--color-line-strong)"
              stroke-dasharray="3 3"
            />
            <line
              x1={192}
              y1={82}
              x2={192}
              y2={250}
              stroke="var(--color-line-strong)"
              stroke-dasharray="3 3"
            />
            {(() => {
              const p0 = polar(192, 166, 68, baseQ)
              const p1 = polar(192, 166, 68, angQ())
              return (
                <>
                  <line
                    x1={192}
                    y1={166}
                    x2={p0.x}
                    y2={p0.y}
                    stroke={tonePale("blue")}
                    stroke-width="2"
                    stroke-dasharray="4 3"
                  />
                  <line
                    x1={192}
                    y1={166}
                    x2={p1.x}
                    y2={p1.y}
                    stroke={toneStroke("blue")}
                    stroke-width="3"
                    stroke-linecap="round"
                  />
                  <circle cx={p1.x} cy={p1.y} r="4.5" fill={toneStroke("blue")} />
                </>
              )
            })()}
            <SvgMath
              x={192}
              y={274}
              w={240}
              tex={`R_{${m()}} q\\quad(\\theta_m = ${(m() * theta).toFixed(2)}\\,\\mathrm{rad})`}
              color="var(--color-body)"
              size={12}
            />
          </g>

          {/* Circle 2: Key R_n k */}
          <g>
            <rect
              x={382}
              y={32}
              width={296}
              height={264}
              rx={14}
              fill="var(--color-paper)"
              stroke="var(--color-line)"
            />
            <text
              x={530}
              y={58}
              text-anchor="middle"
              fill={toneStroke("orange")}
              style={svgTextStyle(12.5, 700)}
            >
              Key 旋转 · 位置 n = {n()}
            </text>
            <circle cx={530} cy={166} r={76} fill="var(--color-surface-subtle)" stroke="var(--color-line)" />
            <line
              x1={446}
              y1={166}
              x2={614}
              y2={166}
              stroke="var(--color-line-strong)"
              stroke-dasharray="3 3"
            />
            <line
              x1={530}
              y1={82}
              x2={530}
              y2={250}
              stroke="var(--color-line-strong)"
              stroke-dasharray="3 3"
            />
            {(() => {
              const p0 = polar(530, 166, 68, baseK)
              const p1 = polar(530, 166, 68, angK())
              return (
                <>
                  <line
                    x1={530}
                    y1={166}
                    x2={p0.x}
                    y2={p0.y}
                    stroke={tonePale("orange")}
                    stroke-width="2"
                    stroke-dasharray="4 3"
                  />
                  <line
                    x1={530}
                    y1={166}
                    x2={p1.x}
                    y2={p1.y}
                    stroke={toneStroke("orange")}
                    stroke-width="3"
                    stroke-linecap="round"
                  />
                  <circle cx={p1.x} cy={p1.y} r="4.5" fill={toneStroke("orange")} />
                </>
              )
            })()}
            <SvgMath
              x={530}
              y={274}
              w={240}
              tex={`R_{${n()}} k\\quad(\\theta_n = ${(n() * theta).toFixed(2)}\\,\\mathrm{rad})`}
              color="var(--color-body)"
              size={12}
            />
          </g>

          {/* Circle 3: Invariant Relative Angle & Dot Product */}
          <g>
            <rect
              x={720}
              y={32}
              width={296}
              height={264}
              rx={14}
              fill="var(--color-paper)"
              stroke={tonePale("blue")}
              stroke-width="1.5"
            />
            <text x={868} y={58} text-anchor="middle" fill="var(--color-ink)" style={svgTextStyle(12.5, 700)}>
              夹角与点积（平移不变）
            </text>
            <circle cx={868} cy={166} r={76} fill="var(--color-surface-subtle)" stroke="var(--color-line)" />
            <line
              x1={784}
              y1={166}
              x2={952}
              y2={166}
              stroke="var(--color-line-strong)"
              stroke-dasharray="3 3"
            />
            <line
              x1={868}
              y1={82}
              x2={868}
              y2={250}
              stroke="var(--color-line-strong)"
              stroke-dasharray="3 3"
            />
            {(() => {
              const pq = polar(868, 166, 68, angQ())
              const pk = polar(868, 166, 68, angK())
              return (
                <>
                  <path
                    d={arcPath(868, 166, 36, angQ(), angK())}
                    fill="none"
                    stroke={toneStroke("blue")}
                    stroke-width="3"
                    stroke-opacity="0.45"
                  />
                  <line
                    x1={868}
                    y1={166}
                    x2={pq.x}
                    y2={pq.y}
                    stroke={toneStroke("blue")}
                    stroke-width="3"
                    stroke-linecap="round"
                  />
                  <line
                    x1={868}
                    y1={166}
                    x2={pk.x}
                    y2={pk.y}
                    stroke={toneStroke("orange")}
                    stroke-width="3"
                    stroke-linecap="round"
                  />
                  <circle cx={pq.x} cy={pq.y} r="4.5" fill={toneStroke("blue")} />
                  <circle cx={pk.x} cy={pk.y} r="4.5" fill={toneStroke("orange")} />
                </>
              )
            })()}
            <SvgMath
              x={868}
              y={274}
              w={260}
              tex={`(R_{${m()}}q)^\\top (R_{${n()}}k) = ${dotVal().toFixed(4)}`}
              color={toneStroke("blue")}
              size={13}
            />
          </g>

          {/* Summary Formula Banner */}
          <rect
            x={110}
            y={324}
            width={840}
            height={52}
            rx={12}
            fill="var(--color-surface-subtle)"
            stroke="var(--color-line)"
          />
          <SvgMath
            x={530}
            y={350}
            w={800}
            tex={`\\text{同步平移 } (m,n) = (${m()},${n()}) \\text{ 时，绝对旋转角改变，但相对夹角 } \\Delta = n - m = ${gap()} \\text{ 与点积 } ${dotVal().toFixed(4)} \\text{ 恒定不变}`}
            color="var(--color-ink)"
            size={13}
          />
        </DiagramCanvas>
      </div>
    </div>
  )
}

/** 7. SWA Ring Buffer & Sink Drill-Down */
function SWARingDrill(p: { spec: ArchSpec; fullscreen?: boolean }) {
  const [stepT, setStepT] = createSignal(5)
  const [sinkBias, setSinkBias] = createSignal<number | null>(0.8)

  const win = 4
  const writeSlot = () => stepT() % win
  const slots = () =>
    Array.from({ length: win }, (_, s) => {
      // Which token currently occupies physical slot s at time stepT?
      const latest = stepT() - ((stepT() - s + win * 10) % win)
      return {
        slot: s,
        token: latest,
        isNew: s === writeSlot(),
        evicted: latest >= win ? latest - win : null,
      }
    })

  const rawScores = [0.6, 0.9, 1.35, 0.75]
  const probs = () => {
    const exps = rawScores.map((v) => Math.exp(v))
    const sinkExp = sinkBias() === null ? 0 : Math.exp(sinkBias()!)
    const denom = exps.reduce((a, b) => a + b, 0) + sinkExp
    return {
      win: exps.map((e) => e / denom),
      sink: sinkExp / denom,
    }
  }

  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 flex-wrap items-center justify-center gap-4 border-b border-line-subtle bg-paper px-4 py-2">
        <div class="flex items-center gap-2 text-caption text-soft">
          <span>当前生成步</span>
          <div
            class={cn(segmented, "max-w-full max-sm:[&>button]:px-1.5")}
            role="group"
            aria-label="切换当前写入步"
          >
            {[4, 5, 6, 7].map((t) => (
              <button
                type="button"
                class={cn(segmentedItem, "px-2.5")}
                aria-pressed={pressed(stepT() === t)}
                onClick={() => setStepT(t)}
              >
                t = {t}
              </button>
            ))}
          </div>
        </div>

        <div class="flex items-center gap-2 text-caption text-soft">
          <span>Attention Sink</span>
          <div
            class={cn(segmented, "max-w-full max-sm:[&>button]:px-1.5")}
            role="group"
            aria-label="切换 Sink 偏置"
          >
            {[
              { label: "关闭", val: null },
              { label: "标准 (0.8)", val: 0.8 },
              { label: "强吸收 (2.2)", val: 2.2 },
            ].map((opt) => (
              <button
                type="button"
                class={cn(segmentedItem, "px-2.5")}
                aria-pressed={pressed(sinkBias() === opt.val)}
                onClick={() => setSinkBias(opt.val)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1060}
          height={380}
          label="SWA 定长环形缓存覆写与 Attention Sink"
          viewKey="drill-swa-ring"
          padding={16}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />

          {/* Left: Physical 4-slot Ring Buffer */}
          <rect
            x={40}
            y={36}
            width={460}
            height={304}
            rx={14}
            fill="var(--color-paper)"
            stroke={toneStroke("teal")}
            stroke-width="1.6"
          />
          <text x={270} y={64} text-anchor="middle" fill={toneStroke("teal")} style={svgTextStyle(13, 700)}>
            定长 Ring Buffer（示例窗口 W = 4）
          </text>
          <SvgMath
            x={270}
            y={86}
            w={380}
            tex={`\\text{写入位置} = t \\bmod W = ${stepT()} \\bmod 4 = \\text{Slot } ${writeSlot()}`}
            color="var(--color-body)"
            size={12}
          />

          <For each={slots()}>
            {(item, i) => (
              <g>
                <rect
                  x={70}
                  y={108 + i() * 54}
                  width={400}
                  height={42}
                  rx={8}
                  fill={item.isNew ? toneWash("blue") : "var(--color-surface-subtle)"}
                  stroke={item.isNew ? toneStroke("blue") : "var(--color-line)"}
                  stroke-width={item.isNew ? "1.8" : "1.1"}
                />
                <text
                  x={88}
                  y={133 + i() * 54}
                  fill={item.isNew ? toneStroke("blue") : "var(--color-soft)"}
                  style={svgTextStyle(11.5, 700, true)}
                >
                  SLOT {item.slot}
                </text>
                <VectorBar
                  x={152}
                  y={119 + i() * 54}
                  w={148}
                  h={20}
                  segments={5}
                  seed={item.token * 37 + 11}
                  tone={item.isNew ? "blue" : "teal"}
                />
                <text x={314} y={133 + i() * 54} fill="var(--color-ink)" style={svgTextStyle(11.5, 600)}>
                  Token T{item.token}
                </text>
                <Show when={item.isNew && item.evicted !== null}>
                  <text
                    x={456}
                    y={133 + i() * 54}
                    text-anchor="end"
                    fill={toneStroke("orange")}
                    style={svgTextStyle(10.5, 600)}
                  >
                    覆盖 T{item.evicted}
                  </text>
                </Show>
              </g>
            )}
          </For>

          <FlowWire d="M 504 188 L 552 188" tone="blue" />

          {/* Right: Joint Softmax with Attention Sink */}
          <rect
            x={556}
            y={36}
            width={464}
            height={304}
            rx={14}
            fill="var(--color-paper)"
            stroke={tonePale("orange")}
            stroke-width="1.5"
          />
          <text x={788} y={64} text-anchor="middle" fill="var(--color-ink)" style={svgTextStyle(13, 700)}>
            窗口 Token 与 Attention Sink 联合 Softmax
          </text>

          {/* Stacked probability bar */}
          {(() => {
            const pr = probs()
            const totalW = 404
            const x0 = 586
            let cursor = x0
            const segments = [
              ...slots().map((sl, idx) => ({
                label: `T${sl.token}`,
                p: pr.win[idx] ?? 0,
                tone: "blue" as const,
              })),
              ...(pr.sink > 0 ? [{ label: "Sink", p: pr.sink, tone: "orange" as const }] : []),
            ]
            return (
              <g>
                {segments.map((seg, idx) => {
                  const w = Math.max(4, seg.p * totalW)
                  const sx = cursor
                  cursor += w
                  const pct = Math.round(30 + (idx % 3) * 22)
                  return (
                    <g>
                      <rect
                        x={sx}
                        y={114}
                        width={Math.max(2, w - 2)}
                        height={38}
                        rx={5}
                        fill={
                          seg.tone === "orange"
                            ? toneStroke("orange")
                            : `color-mix(in srgb, ${toneStroke("blue")} ${pct}%, var(--color-paper))`
                        }
                        stroke={seg.tone === "orange" ? toneStroke("orange") : toneStroke("blue")}
                        stroke-width="1"
                      />
                      <Show when={w >= 40}>
                        <text
                          x={sx + w / 2}
                          y={137}
                          text-anchor="middle"
                          fill={
                            seg.tone === "orange" || pct >= 55
                              ? "var(--color-primary-fg)"
                              : "var(--color-ink)"
                          }
                          style={svgTextStyle(11, 700)}
                        >
                          {Math.round(seg.p * 100)}%
                        </text>
                      </Show>
                      <text
                        x={sx + w / 2}
                        y={170}
                        text-anchor="middle"
                        fill={seg.tone === "orange" ? toneStroke("orange") : "var(--color-soft)"}
                        style={svgTextStyle(10.5, 600)}
                      >
                        {seg.label}
                      </text>
                    </g>
                  )
                })}
              </g>
            )
          })()}

          <SvgMath
            x={788}
            y={224}
            w={420}
            tex={`O_t = \\sum_{j \\in W_t} p_j V_j + p_{\\mathrm{sink}} \\cdot \\mathbf{0}\\quad(\\text{有效 Value 占比 } ${Math.round((1 - probs().sink) * 100)}\\%)`}
            color="var(--color-ink)"
            size={12.5}
          />
          <text x={788} y={272} text-anchor="middle" fill="var(--color-body)" style={svgTextStyle(11.5, 500)}>
            当局部窗口缺少强相关历史 Token 时，Sink 吸收多余注意力权重，
          </text>
          <text x={788} y={294} text-anchor="middle" fill="var(--color-soft)" style={svgTextStyle(11.5, 500)}>
            避免 Softmax 被迫将全部权重分配给无关 Token（且不额外占用 KV 缓存）。
          </text>
        </DiagramCanvas>
      </div>
    </div>
  )
}

/** 8. MSA vs QSA Block Coarse Selection Drill-Down */
function BlockCompareDrill(p: { spec: ArchSpec; fullscreen?: boolean }) {
  const [mode, setMode] = createSignal<"msa" | "qsa">("msa")
  const blockScores = () => (mode() === "msa" ? [0.24, 0.91, 0.19, 0.84] : [0.28, 0.87, 0.22, 0.79])

  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 items-center justify-center border-b border-line-subtle bg-paper px-4 py-2">
        <div
          class={cn(segmented, "max-w-full max-sm:[&>button]:px-1.5")}
          role="group"
          aria-label="对比块级筛选策略"
        >
          <button
            type="button"
            class={cn(segmentedItem, "px-4")}
            aria-pressed={pressed(mode() === "msa")}
            onClick={() => setMode("msa")}
          >
            MSA · 块内最大值
          </button>
          <button
            type="button"
            class={cn(segmentedItem, "px-4")}
            aria-pressed={pressed(mode() === "qsa")}
            onClick={() => setMode("qsa")}
          >
            QSA · 块压缩索引 Key
          </button>
        </div>
      </div>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1060}
          height={380}
          label="MSA 与 QSA 块级稀疏筛选对比"
          viewKey={`drill-blk-${mode()}`}
          padding={16}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />
          <SvgMath
            x={530}
            y={34}
            w={820}
            tex={
              mode() === "msa"
                ? "\\text{MSA（Max-Pool Block Selection）：}\\; s(B_b) = \\max_{j \\in B_b}\\,(q \\cdot k_j)\\quad\\text{保留块内最高相关峰值}"
                : "\\text{QSA（Compressed Block Key）：}\\; \\bar{k}_b = \\operatorname{Pool}(K_{B_b}),\\; s(B_b) = q \\cdot \\bar{k}_b\\quad\\text{每块仅 1 条索引 Key，检索更快}"
            }
            color="var(--color-ink)"
            size={13.5}
          />

          <For each={[0, 1, 2, 3]}>
            {(b) => {
              const hit = () => b === 1 || b === 3
              const y = 76 + b * 68
              return (
                <g opacity={hit() ? 1 : 0.42}>
                  <rect
                    x={56}
                    y={y}
                    width={248}
                    height={52}
                    rx={10}
                    fill="var(--color-paper)"
                    stroke={hit() ? toneStroke("teal") : "var(--color-line)"}
                    stroke-width={hit() ? "1.7" : "1.1"}
                  />
                  <SvgMath
                    x={86}
                    y={y + 26}
                    w={46}
                    tex={`B_${b}`}
                    color={hit() ? toneStroke("teal") : "var(--color-soft)"}
                    size={12}
                  />
                  <VectorBar x={118} y={y + 15} w={168} h={22} segments={6} seed={500 + b * 41} tone="teal" />

                  <FlowWire d={`M 308 ${y + 26} L 386 ${y + 26}`} tone={hit() ? "orange" : "slate"} />

                  <ModuleBox
                    x={390}
                    y={y + 4}
                    w={210}
                    h={44}
                    title={
                      mode() === "msa"
                        ? `块内最大值 ${blockScores()[b].toFixed(2)}`
                        : `块索引 Key 打分 ${blockScores()[b].toFixed(2)}`
                    }
                    subtitle={mode() === "msa" ? "扫描块内 Token 取 max" : "单条压缩 Key 一次点积"}
                    tone={hit() ? "orange" : "slate"}
                  />

                  <Show when={hit()}>
                    <FlowWire d={`M 604 ${y + 26} L 700 ${y + 26} L 700 206 L 748 206`} tone="blue" />
                  </Show>
                </g>
              )
            }}
          </For>

          <ModuleBox
            x={752}
            y={156}
            w={256}
            h={100}
            title={`读取命中块 B1、B3（每块 ${p.spec.blockSize} Token）`}
            subtitle="跳过 B0、B2 整块 KV，减少随机访存"
            tone="blue"
          />
        </DiagramCanvas>
      </div>
    </div>
  )
}

/** 9. GDN vs KDA Decay Matrix Drill-Down */
function DeltaDecayDrill(p: { spec: ArchSpec; fullscreen?: boolean }) {
  const [mode, setMode] = createSignal<"gdn" | "kda">("gdn")
  const decays = () => (mode() === "gdn" ? [0.72, 0.72, 0.72, 0.72, 0.72] : [0.95, 0.22, 0.88, 0.14, 0.91])

  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 items-center justify-center border-b border-line-subtle bg-paper px-4 py-2">
        <div
          class={cn(segmented, "max-w-full max-sm:[&>button]:px-1.5")}
          role="group"
          aria-label="对比衰减粒度"
        >
          <button
            type="button"
            class={cn(segmentedItem, "px-4")}
            aria-pressed={pressed(mode() === "gdn")}
            onClick={() => setMode("gdn")}
          >
            GDN · 标量统一衰减
          </button>
          <button
            type="button"
            class={cn(segmentedItem, "px-4")}
            aria-pressed={pressed(mode() === "kda")}
            onClick={() => setMode("kda")}
          >
            KDA · 逐通道独立衰减
          </button>
        </div>
      </div>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1060}
          height={380}
          label="GDN 标量衰减与 KDA 逐通道衰减对比"
          viewKey={`drill-delta-${mode()}`}
          padding={16}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />
          <SvgMath
            x={530}
            y={34}
            w={820}
            tex={
              mode() === "gdn"
                ? "\\text{GDN（标量衰减）：}\\; S_t = \\alpha_t S_{t-1} + \\beta_t \\Delta_t k_t^\\top\\quad(\\alpha_t \\in (0,1)\\text{ 对全矩阵统一缩放})"
                : "\\text{KDA（逐通道衰减）：}\\; S_t = \\operatorname{Diag}(\\boldsymbol{\\alpha}_t) S_{t-1} + \\beta_t \\Delta_t k_t^\\top\\quad(\\text{不同特征通道独立保留或衰减})"
            }
            color="var(--color-ink)"
            size={13.5}
          />

          {/* Decay vector / scalar */}
          <text
            x={156}
            y={96}
            text-anchor="middle"
            fill={toneStroke("orange")}
            style={svgTextStyle(12.5, 700)}
          >
            {mode() === "gdn" ? "标量衰减因子" : "逐通道衰减向量"}
          </text>
          <For each={decays()}>
            {(a, r) => (
              <g>
                <rect
                  x={106}
                  y={114 + r() * 38}
                  width={100}
                  height={28}
                  rx={6}
                  fill={`color-mix(in srgb, ${toneStroke("orange")} ${Math.round(14 + a * 72)}%, var(--color-paper))`}
                  stroke={toneStroke("orange")}
                  stroke-width="1.2"
                />
                <text
                  x={156}
                  y={132 + r() * 38}
                  text-anchor="middle"
                  fill={a > 0.6 ? "var(--color-primary-fg)" : "var(--color-ink)"}
                  style={svgTextStyle(11.5, 700, true)}
                >
                  {a.toFixed(2)}
                </text>
              </g>
            )}
          </For>

          <OpCircle cx={260} cy={204} r={16} tex="\odot" tone="slate" />

          {/* Previous State S_{t-1} */}
          <text x={410} y={96} text-anchor="middle" fill={toneStroke("teal")} style={svgTextStyle(12.5, 700)}>
            上一时刻状态矩阵
          </text>
          <For each={[0, 1, 2, 3, 4]}>
            {(r) => (
              <For each={[0, 1, 2, 3, 4]}>
                {(c) => {
                  const base = 0.25 + (((r * 3 + c * 5 + 1) % 7) / 7) * 0.65
                  return (
                    <rect
                      x={318 + c * 38}
                      y={114 + r * 38}
                      width={32}
                      height={28}
                      rx={5}
                      fill={`color-mix(in srgb, ${toneStroke("teal")} ${Math.round(14 + base * 70)}%, var(--color-paper))`}
                      stroke={tonePale("teal")}
                    />
                  )
                }}
              </For>
            )}
          </For>

          <FlowWire d="M 520 204 L 586 204" tone="teal" />

          {/* Decayed State */}
          <text x={718} y={96} text-anchor="middle" fill={toneStroke("blue")} style={svgTextStyle(12.5, 700)}>
            {mode() === "gdn" ? "衰减后状态（整体统一缩放）" : "衰减后状态（按通道选择性保留）"}
          </text>
          <For each={decays()}>
            {(a, r) => (
              <For each={[0, 1, 2, 3, 4]}>
                {(c) => {
                  const base = 0.25 + (((r() * 3 + c * 5 + 1) % 7) / 7) * 0.65
                  const after = base * a
                  return (
                    <rect
                      x={626 + c * 38}
                      y={114 + r() * 38}
                      width={32}
                      height={28}
                      rx={5}
                      fill={`color-mix(in srgb, ${toneStroke("blue")} ${Math.round(8 + after * 78)}%, var(--color-paper))`}
                      stroke={tonePale("blue")}
                    />
                  )
                }}
              </For>
            )}
          </For>

          <FlowWire d="M 826 204 L 870 204" tone="orange" />
          <ModuleBox
            x={874}
            y={160}
            w={148}
            h={88}
            title="+ Delta 增量"
            subtitleTex="\beta_t (v_t - S^\top k_t)k_t^\top"
            tone="orange"
          />

          <text x={530} y={346} text-anchor="middle" fill="var(--color-body)" style={svgTextStyle(12, 500)}>
            {mode() === "gdn"
              ? "Qwen3.5 采用 GDN：每头共用 1 个标量衰减门，计算开销低、易于硬件并行。"
              : "Kimi-K3.1 采用 KDA：为每个 Key 维度独立学习衰减率，可按维度选择性保留历史状态。"}
          </text>
        </DiagramCanvas>
      </div>
    </div>
  )
}

export function ExtendedDrillContent(p: { drill: DrillId; spec: ArchSpec; fullscreen?: boolean }) {
  return (
    <Switch>
      <Match when={p.drill === "rope-geom"}>
        <RoPEGeomDrill spec={p.spec} fullscreen={p.fullscreen} />
      </Match>
      <Match when={p.drill === "swa-ring"}>
        <SWARingDrill spec={p.spec} fullscreen={p.fullscreen} />
      </Match>
      <Match when={p.drill === "block-cmp"}>
        <BlockCompareDrill spec={p.spec} fullscreen={p.fullscreen} />
      </Match>
      <Match when={p.drill === "delta-decay"}>
        <DeltaDecayDrill spec={p.spec} fullscreen={p.fullscreen} />
      </Match>
    </Switch>
  )
}
