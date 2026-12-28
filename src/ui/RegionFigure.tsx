import { createMemo, Show, untrack } from "solid-js"
import type { View } from "../controller"
import { inLoop, expertWidth, residualName, denseName, moeName, range, type Layer } from "../domain/model"
import { describeLayer } from "../domain/overview"
import { executionSlots, type RegionLayout, type Focus } from "../domain/regions"
import { Embedding, Output } from "./Terminals"
import { LayerTile } from "./Overview"
import { MathLabel, Target, Wire } from "./Glyphs"
import { DepthResidual, LatentExperts, SparseBanks } from "./MixingFigures"
import type { JSX } from "@solidjs/web"

type Region = RegionLayout["groups"][number]
type Props = View & { g: RegionLayout; openGate: () => void; pick: (focus: Focus, reopen?: boolean) => void }
const blue = "var(--color-mech-attn)",
  teal = "var(--color-mech-mhc)"
function RegionButton(p: Props & { region: Region; x: number; y: number; width: number }) {
  const { region: r, x, y, width: w } = p
  const selected = p.g.active === r
  const textX = w / 2 - (w < 112 ? 5 : 0)
  const accent = r.kind === "block" ? teal : blue
  const title = r.kind === "loop" ? `Loop · ${p.ctx.m.loop!.cycles} 轮` : r.label
  const span = `L${r.start} – L${r.end - 1}`
  const matches = new Set(p.ctx.m.layers.slice(r.start, r.end).flatMap((l) => describeLayer(p.ctx.m, l).tags))
  return (
    <g
      transform={`translate(${x - w / 2} ${y - 26})`}
      data-region={r.label}
      opacity={p.c.highlight() === "全部" || matches.has(p.c.highlight()) ? 1 : 0.38}
    >
      <Target
        name={title + " " + span}
        expanded={selected}
        hint={selected ? "收起分区" : "展开分区"}
        action={() => p.pick(selected ? "closed" : r.start, !selected)}
      >
        <rect
          class="tileOutline"
          width={w}
          height="52"
          rx="6"
          fill={
            selected
              ? r.kind === "block"
                ? "var(--color-mech-mhc-wash)"
                : "var(--color-mech-attn-wash)"
              : "var(--color-surface-subtle)"
          }
          stroke={selected ? accent : "var(--color-tile-border)"}
          stroke-width={selected ? 1.7 : 1.1}
        />
        <text
          class="mid"
          x={textX}
          y="21"
          style={{ "font-size": w < 112 ? "12px" : w < 124 ? "14px" : "15px" }}
          fill={selected ? accent : "var(--color-ink)"}
        >
          {title}
        </text>
        <text class="caption" x={textX} y="41" style={{ "font-size": "13px" }}>
          {span}
        </text>
        <path
          transform={`translate(${w - (w < 112 ? 7 : 10)} 16)`}
          d={selected ? "M-4 2L0 -2L4 2" : "M-4 -2L0 2L4 -2"}
          stroke={accent}
          stroke-width="1.7"
          fill="none"
        />
      </Target>
    </g>
  )
}

function RegionOutput(p: { g: RegionLayout; x: number; y: number; attnRes?: boolean }) {
  const { g, x, y } = p
  const end = g.inlineOutput ? g.width - 234 : g.width / 2 - 91
  const outY = g.inlineOutput ? y : g.top - 43
  const path = g.inlineOutput
    ? `M${x} ${y}H${end - 39}`
    : `M${x} ${y}H${g.width - 10}V${outY - 41}H${end - 61}V${outY}H${end - 39}`
  return (
    <>
      <Wire d={path} />
      <Output x={end} y={outY} attnRes={!!p.attnRes} compact />
    </>
  )
}

function LoopStrip(p: Props) {
  const { g } = p,
    w = g.width,
    y = g.loopY
  const stacked = w < 640
  const start = stacked ? 6 : 106,
    end = w - (g.inlineOutput ? 296 : 24)
  const span = end - start
  const compact = span < 520
  const gateWidth = compact ? 54 : 110
  const bw = Math.min(145, (span - gateWidth - (compact ? 68 : 104)) / 3)
  const loopWidth = Math.max(98, bw)
  const gap = (span - 2 * bw - loopWidth - gateWidth) / 3
  const a = start + bw / 2,
    c = end - bw / 2
  const left = start + bw + gap,
    right = left + loopWidth
  const gate = right + gap + gateWidth / 2
  const entry = left - gap / 2,
    exit = end - bw - gap / 2
  const center = (entry + exit) / 2
  return (
    <g data-mechanism="loop">
      <defs>
        <marker id="recur" orient="auto" markerWidth="6" markerHeight="6" refX="5" refY="3" viewBox="0 0 6 6">
          <path d="M0 0L6 3L0 6Z" fill={blue} />
        </marker>
      </defs>
      <Embedding compact x={stacked ? a : 52} y={stacked ? 14 : y} />
      <Wire d={stacked ? `M${a} 46V${y - 27}` : `M69 ${y}H${start - 1}`} />
      <RegionOutput g={g} x={end} y={y} />
      <Wire d={`M${a + bw / 2} ${y}H${left - 1}`} />
      <Wire d={`M${right} ${y}H${gate - gateWidth / 2 - 1}`} />
      <Wire d={`M${gate + gateWidth / 2} ${y}H${c - bw / 2 - 1}`} />
      <path
        data-feedback="loop"
        d={`M${exit} ${y}V${y - 43}Q${exit} ${y - 54} ${exit - 11} ${y - 54}H${entry + 11}Q${entry} ${y - 54} ${entry} ${y - 43}V${y - 2}`}
        fill="none"
        stroke={blue}
        stroke-width="2.2"
        marker-end="url(#recur)"
      />
      <circle cx={exit} cy={y} r="3" fill={blue} />
      <text x={center} y={y - 35} fill={blue} class="mid">
        {compact ? "共享权重" : "首轮返回 · 共享权重"}
      </text>
      <Wire
        dashed
        d={`M${entry} ${y}V${y + 32}Q${entry} ${y + 39} ${entry + 7} ${y + 39}H${gate - 7}Q${gate} ${y + 39} ${gate} ${y + 32}V${y + (compact ? 24 : 20)}`}
      />
      <g transform={`translate(${gate} ${y})`}>
        <Target name="Damp Gate" hint="查看门控公式和循环边界" action={p.openGate}>
          <ellipse
            rx={gateWidth / 2}
            ry={compact ? 23 : 19}
            class="tileOutline"
            fill="var(--color-primary-soft)"
            stroke="var(--color-primary-border)"
          />
          <text class="mid" y={compact ? -2 : 5} style={{ "font-size": compact ? "13px" : "15px" }}>
            {compact ? (
              <>
                Damp
                <tspan x="0" dy="14">
                  Gate
                </tspan>
              </>
            ) : (
              "Damp Gate"
            )}
          </text>
        </Target>
      </g>
      {g.inlineOutput && (
        <>
          <text class="caption" x={a} y={y + 46}>
            进入循环
          </text>
          <text class="caption" x={c} y={y + 46}>
            第二轮退出
          </text>
        </>
      )}
      <MathLabel x={(start + end) / 2} y={y + 60} width={300} tex={"x_{k+1}=x_k+\\beta_k(z_k-x_k)"} />
      {g.groups.map((r, i) => (
        <RegionButton
          {...p}
          x={[a, left + loopWidth / 2, c][i]}
          y={y}
          width={i === 1 ? loopWidth : bw}
          region={r}
        />
      ))}
    </g>
  )
}

function BlockStrip(p: Props) {
  const { g } = p,
    cols = g.groupCols
  const pitch = g.blockPitchWidth / cols,
    bw = Math.min(142, pitch - 18)
  const x = (i: number) => 112 + pitch * ((i % cols) + 0.5),
    y = (i: number) => 37 + g.groupPitch * Math.floor(i / cols)
  const bus = 92
  const focus = g.active ? g.groups.indexOf(g.active) : -1
  return (
    <g data-mechanism="blocks">
      <Embedding x={46} y={y(0)} compact />
      <Wire d={`M63 ${y(0)}H${x(0) - bw / 2 - 1}`} />
      <RegionOutput g={g} x={x(g.groups.length - 1) + bw / 2} y={y(g.groups.length - 1)} attnRes />
      {g.groups.map((r, i) => {
        const next = i + 1
        const path =
          next % cols
            ? `M${x(i) + bw / 2} ${y(i)}H${x(next) - bw / 2 - 1}`
            : `M${x(i) + bw / 2} ${y(i)}H${x(i) + bw / 2 + 14}V${y(i) + 51}H108V${y(next)}H${x(next) - bw / 2 - 1}`
        return (
          <g>
            {next < g.groups.length && <Wire d={path} />}
            <RegionButton {...p} region={r} x={x(i)} y={y(i)} width={bw} />
          </g>
        )
      })}
      {focus >= 0 && (
        <g fill="none" stroke={teal} stroke-width="1.6" stroke-dasharray="4 3" data-depth={focus}>
          {range(Math.floor(focus / cols) + 1).map((row) => {
            const start = row * cols,
              end = Math.min(start + cols - 1, focus),
              lane = y(start) + 38
            return (
              <g>
                <path d={`M${bus} ${lane}H${x(end)}`} />
                {range(end - start + 1).map((j) => (
                  <path d={`M${x(start + j)} ${lane}V${y(start) + 26}`} />
                ))}
              </g>
            )
          })}
          <circle cx={bus} cy={y(0)} r="2.5" fill={teal} stroke="none" />
          <path d={`M${bus} ${y(0)}V${y(focus) + 38}`} />
          <path fill={teal} stroke="none" d={`M${x(focus)} ${y(focus) + 26}l-5 7h10Z`} />
        </g>
      )}
    </g>
  )
}

function Panel(p: {
  x: number
  y: number
  w: number
  scale: number
  title: string
  meta: string
  open: () => void
  children: JSX.Element
}) {
  return (
    <g transform={`translate(${p.x} ${p.y})`}>
      <Target name={"查看 " + p.title} hint="进入模块详情" action={p.open}>
        <rect
          class="tileOutline"
          width={p.w}
          height={p.scale * 148 + 53}
          fill="var(--color-paper)"
          stroke="var(--color-line)"
          rx="8"
        />
        <text class="sectionTitle" x="16" y="26">
          {p.title}
        </text>
        <text class="note" text-anchor="end" x={p.w - 38} y="25">
          {p.meta}
        </text>
        <path d={`M${p.w - 24} 15l6 5 -6 5`} fill="none" stroke={blue} stroke-width="1.7" />
        <g transform={`translate(${(p.w - 620 * p.scale) / 2} 40) scale(${p.scale})`}>{p.children}</g>
      </Target>
    </g>
  )
}

function Comparison(p: Props & { layer: Layer }) {
  const { g, layer: l } = p,
    m = p.ctx.m,
    slots = executionSlots(m, l)
  if (residualName(m) === "AttnRes")
    return (
      <>
        <Panel
          {...g.panels[0]}
          title={l.index ? "AttnRes" : "RMSNorm"}
          meta="Attention 输入"
          open={() => p.c.jump(l, "read")}
        >
          <DepthResidual m={m} l={l} />
        </Panel>
        <Panel
          {...g.panels[1]}
          title={l.experts ? moeName(m) : denseName(m)}
          meta={l.experts ? `路由 ${expertWidth(m, l)} · 共享 ${m.dim}` : "稠密前馈"}
          open={() => p.c.jump(l, "ffn")}
        >
          {l.experts ? (
            <LatentExperts m={m} l={l} />
          ) : (
            <>
              <text x="63" y="80" class="layerNumber">
                {m.dim}
              </text>
              <Wire d="M109 74H179" />
              <path
                d="M180 57L298 27V121L180 91Z M322 27L440 57V91L322 121Z"
                fill="var(--color-mech-moe-wash)"
                stroke="var(--color-mech-moe-mark)"
              />
              <text x="310" y="18" class="caption">
                {l.intermediate}
              </text>
              <Wire d="M441 74H511" />
              <text x="555" y="80" class="layerNumber">
                {m.dim}
              </text>
            </>
          )}
        </Panel>
      </>
    )
  return (
    <>
      <Panel
        {...g.panels[0]}
        title={inLoop(m, l) ? "第一轮 · DSA" : "DSA"}
        meta={`执行位置 ${slots[0]}`}
        open={() => p.c.jump(l, "attn")}
      >
        <SparseBanks m={m} l={l} second={false} />
      </Panel>
      {inLoop(m, l) ? (
        <Panel
          {...g.panels[1]}
          title="第二轮 · 双缓存"
          meta={`执行位置 ${slots[1]}`}
          open={() => {
            p.c.jump(l, "attn")
            p.c.update({ path: 1 })
          }}
        >
          <SparseBanks m={m} l={l} second />
        </Panel>
      ) : (
        <Panel
          {...g.panels[1]}
          title="索引共享"
          meta={`Top-${m.budget}`}
          open={() => p.c.jump(m.layers[l.selection!], "attn")}
        >
          <text x="310" y="64" class="sectionTitle" text-anchor="middle">
            {l.selection === l.index ? "本层计算 Top-K" : `使用 L${l.selection} 的 Top-K 位置`}
          </text>
          <text x="310" y="101" class="caption">
            各层独立计算 Q 和 KV
          </text>
        </Panel>
      )}
    </>
  )
}

export function RegionFigure(props: Props) {
  // Architecture keys the grid by width and group. Only the selection changes within a grid.
  const p = untrack(() => ({ ...props }))
  const { g } = p,
    m = p.ctx.m,
    current = () => m.layers[props.g.index]
  const relations = createMemo(() => {
    const l = current()
    const result = new Map<number, string>()
    if (l.selection !== null && l.selection !== l.index) result.set(l.selection, "index")
    return result
  })
  const name = g.active?.label
  const share = g.tiles.filter(({ l }) => l.selection === g.active?.start).length
  return (
    <g data-region-view="">
      {m.loop ? <LoopStrip {...p} /> : <BlockStrip {...p} />}
      {g.active && (
        <>
          <path d={`M16 ${g.top + 3}H${g.width - 16}`} stroke="var(--color-line)" />
          <text class="sectionTitle" x="22" y={g.top + 31}>
            {name} · {g.tiles.length} 层
          </text>
          {g.active.kind === "loop" && (
            <text class="note" text-anchor="end" x={g.width - 22} y={g.top + 31}>
              每 {share} 层共享 Top-K
            </text>
          )}
          {g.tiles.map((tile, i) => {
            const prev = g.tiles[i - 1],
              x = tile.x - tile.w / 2
            return (
              <>
                {prev && (
                  <Wire
                    d={
                      tile.y === prev.y
                        ? `M${prev.x + prev.w / 2} ${prev.y}H${x - 1}`
                        : `M${prev.x + prev.w / 2} ${prev.y}h12V${prev.y + g.pitch / 2}H${x - 12}V${tile.y}H${x - 1}`
                    }
                  />
                )}
                <LayerTile
                  {...p}
                  tile={tile}
                  narrowSharing={tile.w < 136}
                  mixed
                  selectable
                  relations={relations()}
                  current={current()}
                  activate={(t) => p.pick(t.index)}
                />
              </>
            )
          })}
          <Show keyed when={current()}>
            {(l) => (
              <>
                <g transform={`translate(0 ${g.detail})`}>
                  <text class="sectionTitle" x="22" y="24">
                    L{l.index} · {l.attention}
                  </text>
                  <Target name={`进入 L${l.index} 层图`} hint="查看完整层结构" action={() => p.c.jump(l)}>
                    <rect
                      class="tileOutline"
                      x={g.width - 125}
                      y="1"
                      width="107"
                      height="32"
                      rx="7"
                      fill="var(--color-primary-soft)"
                      stroke="var(--color-primary-border)"
                    />
                    <text class="mid" fill={blue} x={g.width - 77} y="22">
                      进入层图
                    </text>
                    <path
                      d={`M${g.width - 37} 13l4.5 4.2 -4.5 4.2`}
                      fill="none"
                      stroke={blue}
                      stroke-width="1.6"
                      stroke-linecap="round"
                      stroke-linejoin="round"
                    />
                  </Target>
                </g>
                <Comparison {...p} layer={l} />
              </>
            )}
          </Show>
        </>
      )}
    </g>
  )
}
