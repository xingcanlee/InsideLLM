import { buildLesson, sceneForLayer, stageIndexForOp } from "../domain/attention-lab/scenes"
import { cn, dialogStyle, dialogHeader, iconButton, button, paragraph } from "./styles"
import { Formula, Value } from "./Formula"
import { createEffect, createSignal, untrack } from "solid-js"
import { graphFor, layoutKey, size, type Layout } from "../domain/graph"
import { inLoop, label, pressed } from "../domain/model"
import layoutData from "../generated/layouts.json"
import type { View } from "../controller"
import { boundaries, gate } from "../domain/fusion"
import { DiagramCanvas, type CanvasControls } from "./DiagramCanvas"
import { Connections, GroupBoundary } from "./OperatorParts"
import { categories, logicalShape } from "../domain/mechanisms/operators"
import { nodeFormula } from "../domain/mechanisms/formulas"
import { isRead } from "../domain/steps"
import { readoutBox, ReadoutRow } from "./Readout"
import { OperationFigure } from "./OperationFigure"
import { Icon } from "../visuals"

export function Operators(p: View) {
  const { c } = p,
    { m, l, phase } = p.ctx
  const step = untrack(c.step)
  const ops = graphFor(m, l, step, phase)
  const layout = (layoutData as unknown as Record<string, Layout>)[layoutKey(ops)]
  const readout = isRead(step) && !m.hy4 && !m.gated && !ops.some((op) => op.id === "attnres")
  const multi = m.streams > 1
  const box = (i: number) =>
    readout ? readoutBox(ops[i].id, multi) : { x: layout.nodes[i][0], y: layout.nodes[i][1], ...size }
  const preferred = {
    memory: "gate",
    attn: inLoop(m, l) && c.route.path === 1 ? "joint" : "attn-score",
    ffn: l.experts ? "router" : "mul",
    read: m.hy4 ? "collapse" : m.kimi ? "attnres" : "reduce",
    mix: m.hy4 ? "collapse" : m.kimi ? "attnres" : "reduce",
    write: "sum",
    inject: "sum",
    taps: "cat",
    head: "sample",
  }[step.id]
  const status = () => {
    if (c.route.tab !== 2 || l.draft || !m.flash) return null
    if (step.part === "engram")
      return { label: "Engram Gate", text: gate(c.scenario), members: ["dot", "sqrt", "gate", "update"] }
    if (step.part !== "mhc") return null
    const n = step.id === "read" ? l.index - 1 : step.id === "write" ? l.index + 1 : l.index
    const found = boundaries(m, l, c.scenario).find((b) =>
      n === l.index ? b.inside : b.from === n || b.to === n,
    )
    if (!found) return null
    const verdict = found.status === "blocked" ? "已阻断" : found.status === "eligible" ? "候选" : "待确认"
    return {
      label: "Mega-mHC · " + found.title,
      text: verdict + "，" + found.reason,
      members: ["reduce", "norm", "post", "sum", "mix"],
    }
  }
  const active = () =>
    ops.find((n) => n.id === c.route.op) ?? ops.find((n) => n.id === preferred) ?? ops[ops.length - 1]
  const formula = () =>
    step.id === "memory" && !l.ple && !c.route.mask && ["gate", "update"].includes(active().id)
      ? "g_j=0\\implies x'_j=x_j"
      : nodeFormula(active(), multi)
  const symbols = () => {
    if (step.part !== "csa") return ""
    const definitions: Record<string, string> = {
      N: "历史位置数",
      H: "查询头数",
      W: "窗口内有效位置数",
      K: "可见键数",
      B: "候选块数",
      k: "每个索引头选中的块数",
    }
    return (active().outputs.out.match(/\b[HKNWBk]\b/g) ?? [])
      .map((key) => key + " 为" + definitions[key])
      .join("，")
  }
  const edges = ops.flatMap((op) => Object.values(op.inputs).map((ref) => [ref.node, op.id]))
  const adjacent = (id: string) =>
    id !== active().id && edges.some((edge) => edge.includes(active().id) && edge.includes(id))
  let dialog!: HTMLDialogElement, controls: CanvasControls | undefined
  const [fullscreen, setFullscreen] = createSignal(false)
  const compact = ops.length <= 5
  const groups = [...new Set(ops.flatMap((op) => (op.repeat ? [op.repeat] : [])))]
  const close = () => c.update({ op: "" })
  let backdropPress = false
  function outside(e: MouseEvent) {
    const b = dialog.getBoundingClientRect()
    return (
      e.target === dialog &&
      (e.clientX < b.left || e.clientX >= b.right || e.clientY < b.top || e.clientY >= b.bottom)
    )
  }
  function reveal(id: string) {
    const { x, y, width, height } = box(ops.findIndex((n) => n.id === id))
    controls?.reveal(x, y, width, height)
  }
  function select(id: string) {
    dialog.querySelector(".ports")?.scrollTo(0, 0)
    c.update({ op: id })
    reveal(id)
  }
  createEffect(
    () => true,
    () => {
      dialog.showModal()
      dialog.querySelector<SVGGElement>('[aria-pressed="true"]')?.focus({ preventScroll: true })
      return () => dialog.close()
    },
  )
  return (
    <dialog
      data-fullscreen={fullscreen() ? "true" : undefined}
      class={cn(
        dialogStyle,
        "operatorDialog",
        step.part,
        fullscreen()
          ? "fixed inset-0 h-dvh max-h-dvh w-dvw max-w-none rounded-none border-0"
          : cn(
              "h-[min(93dvh,980px)] w-[min(96vw,1340px)] max-md:h-[94dvh] max-md:w-[97vw]",
              !readout &&
                layout.height < 420 &&
                layout.width / layout.height > 2.2 &&
                "wideGraph h-[min(86dvh,640px)] max-md:h-[94dvh]",
              compact && "compactGraph h-[min(90dvh,558px)] w-[min(94vw,988px)] max-md:h-[min(89dvh,646px)]",
              readout && !multi && "soloRead h-[min(90dvh,435px)]",
              !readout && layout.height < 270 && "shortGraph h-[min(89dvh,450px)]",
            ),
      )}
      ref={dialog}
      aria-label="算子图"
      onPointerDown={(e) => {
        backdropPress = e.button === 0 && outside(e)
      }}
      onClick={(e) => {
        if (backdropPress && outside(e)) close()
        backdropPress = false
      }}
      onKeyDown={(e) => {
        if (
          e.key.toLowerCase() === "f" &&
          !e.ctrlKey &&
          !e.metaKey &&
          !e.altKey &&
          !e.isComposing &&
          !(e.target instanceof Element && e.target.closest("input,textarea,select,[contenteditable]"))
        ) {
          e.preventDefault()
          setFullscreen((v) => !v)
        }
      }}
      onCancel={(e) => {
        e.preventDefault()
        if (fullscreen()) setFullscreen(false)
        else close()
      }}
    >
      <div
        class={cn(
          dialogHeader,
          "graphBar text-ui [&>span]:rounded-md [&>span]:bg-surface-muted [&>span]:px-2 [&>span]:py-0.5 [&>span]:text-caption [&>span]:font-medium [&>span]:text-soft",
        )}
      >
        <b>
          {label(l)} / {step.name}
        </b>
        <span>{ops.length} 个节点</span>
        {step.id === "attn" && !l.draft && (
          <button
            class={cn(button, "ml-auto h-[32px] px-2.5 text-caption text-primary")}
            onClick={() => {
              const lesson = buildLesson(m, l, sceneForLayer(l))
              c.openLab(undefined, stageIndexForOp(lesson, active().id))
            }}
          >
            原理推演
          </button>
        )}
        <button
          class={cn(iconButton, !(step.id === "attn" && !l.draft) && "ml-auto")}
          aria-label="关闭算子图"
          onClick={close}
        >
          <Icon name="close" />
        </button>
      </div>
      <div class="graphBody grid h-[calc(100%-54px)] grid-cols-[minmax(0,1fr)_318px] grid-rows-[minmax(0,1fr)] max-md:grid-cols-1 max-md:grid-rows-[minmax(0,1fr)_min(37dvh,290px)]">
        <div class="graphSurface relative flex min-h-0 min-w-0 flex-col bg-graph-bg">
          <DiagramCanvas
            label="算子依赖图"
            width={readout ? 584 : layout.width}
            height={readout ? (multi ? 382 : 210) : layout.height}
            controls={(v) => (controls = v)}
            fullscreen={fullscreen()}
            onFullscreen={() => setFullscreen((v) => !v)}
            padding={12}
            maxFit={fullscreen() ? 2.4 : 1.55}
          >
            <defs>
              {["neutral", "linked"].map((t) => (
                <marker
                  id={t}
                  viewBox="0 0 10 10"
                  refX="9"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto"
                >
                  <path
                    d="M0 0L10 5L0 10Z"
                    fill={t === "linked" ? "var(--accent)" : "var(--color-wire-arrow)"}
                  />
                </marker>
              ))}
            </defs>
            {groups.map((group) => (
              <GroupBoundary ops={ops} layout={layout} group={group} />
            ))}
            {!readout &&
              layout.lines.map((line, i) => {
                const related = () => edges[i].includes(active().id)
                return (
                  <path
                    class={related() ? "edge related" : "edge"}
                    d={line}
                    marker-end={related() ? "url(#linked)" : "url(#neutral)"}
                  />
                )
              })}
            {ops.map((op, i) => {
              const { x, y, width, height } = box(i)
              return (
                <g
                  transform={`translate(${x} ${y})`}
                  tabindex="0"
                  role="button"
                  data-op={op.id}
                  aria-label={op.name}
                  aria-pressed={pressed(active().id === op.id)}
                  class={`opDrawing ${readout ? "opBand" : "flowNode"} ${adjacent(op.id) ? "related" : ""} ${status()?.members.includes(op.id) ? "mapped" : ""}`}
                  onFocus={() => reveal(op.id)}
                  onClick={() => select(op.id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault()
                      select(op.id)
                    }
                  }}
                >
                  <title>{op.name}</title>
                  <rect width={width} height={height} class="opHotspot" />
                  {readout && <path class="selectionLine" d={`M2 3V${height - 3}`} />}
                  {readout ? (
                    <ReadoutRow
                      id={op.id}
                      name={op.name}
                      shape={op.outputs.out}
                      multi={multi}
                      unitOffset={!!m.swigluOai}
                      local={!!op.inputs.h}
                    />
                  ) : (
                    <OperationFigure {...p} op={op} />
                  )}
                </g>
              )
            })}
          </DiagramCanvas>
        </div>
        <section
          class="ports scroll-surface min-w-0 scroll-stable overflow-auto overscroll-contain border-l border-line bg-paper p-5 max-md:border-t max-md:border-l-0 max-md:p-3"
          aria-live="polite"
        >
          <div class="opFocus">
            <div class="flex flex-col items-start max-md:flex-row max-md:items-center max-md:gap-2">
              <small class="mb-1.5 inline-flex shrink-0 items-center rounded-md bg-wash px-2 py-0.5 text-caption font-medium text-accent max-md:mb-0">
                {categories[active().kind]}
              </small>
              <h2 class="max-w-full min-w-0 truncate text-heading font-semibold text-ink max-md:text-subhead">
                {active().name}
              </h2>
            </div>
          </div>
          <div class="opShape flex min-h-11 items-center justify-between gap-2 border-b border-line-subtle py-2.5 text-ui text-soft">
            <span>{active().repeat ? "单专家输出维度" : "输出维度"}</span>
            <span class="font-medium text-ink">
              <Value text={active().outputs.out} />
            </span>
          </div>
          <div class="opEquation my-3 scroll-surface grid min-h-[124px] grid-cols-1 grid-rows-[auto_1fr] overflow-auto rounded-xl border border-line bg-surface-subtle/60 px-3 py-3 [&>.formula]:my-1.5 [&>.formula]:block [&>.formula]:self-center [&>.formula]:text-center">
            <div class="flex h-5 items-center justify-between">
              <h4 class="text-caption font-semibold text-soft">{formula() ? "算子公式" : "模块公式"}</h4>
              {active().sourceLayer !== undefined && (
                <button
                  class={cn(button, "jumpSource py-1 text-primary")}
                  onClick={() =>
                    c.jump(m.layers[active().sourceLayer!], step.id === "taps" ? "read" : "attn")
                  }
                >
                  查看来源 L{active().sourceLayer} <Icon name="link" />
                </button>
              )}
            </div>
            <Formula
              tex={
                formula() ??
                (step.id === "memory" && !l.ple && !c.route.mask ? "g_j=0 \\implies x'_j=x_j" : step.formula)
              }
            />
          </div>
          {status() && (
            <div class="implementation mt-3 rounded-xl border border-primary-border bg-primary-soft p-3 text-caption text-body">
              <b class="font-semibold text-ink">{status()!.label}</b>
              <p class={cn(paragraph, "mt-2 mb-1.5 text-caption")}>{status()!.text}</p>
              <small class="text-soft">虚线标出融合涉及的逻辑算子。</small>
            </div>
          )}
          <Connections ops={ops} active={active()} select={select} />
          {active().repeat?.output === active().id && (
            <div class="flex justify-between border-b border-line-subtle py-3 text-ui text-soft">
              <span>专家组输出维度</span>
              <span class="font-medium text-ink">
                <Value text={logicalShape(active())} />
              </span>
            </div>
          )}
          {symbols() && <p class={cn(paragraph, "mt-3 text-caption")}>{symbols()}。</p>}
          {(active().repeat || active().id === "aggregate") && (
            <p class={cn(paragraph, "mt-3 text-caption")}>
              每个 Token 选中 {l.top}{" "}
              个路由专家，框内展示单个专家的计算。整组维度表示逻辑形状，执行时可融合计算。
            </p>
          )}
        </section>
      </div>
    </dialog>
  )
}
