import { useModal } from "./useModal"
import { sceneForLayer } from "../domain/attention-lab/scenes"
import { buildArchSpec, modulePath, moduleStage, spineArchForScene } from "./attention-lab/flow/spec"
import { cn, dialogStyle, dialogHeader, iconButton, button, paragraph } from "./styles"
import { Formula, Value } from "./Formula"
import { inputProducer, nodeNote, nodeRole, roleLabels } from "../domain/mechanisms/operatorDetails"
import { href, initial } from "../domain/navigation"
import { createMemo, createSignal, Show, untrack } from "solid-js"
import { graphFor, layoutKey, size, type Layout } from "../domain/graph"
import { inLoop, label, pressed, usesOffsetNorm } from "../domain/model"
import layoutData from "../generated/layouts.json"
import type { View } from "../controller"
import { operatorFusion } from "../domain/fusion"
import { DiagramCanvas, type CanvasControls } from "./DiagramCanvas"
import { Connections, GroupBoundary } from "./OperatorParts"
import { categories, logicalShape, shapeSymbols } from "../domain/mechanisms/operators"
import { maskedMemoryFormula, nodeFormula } from "../domain/mechanisms/formulas"
import { isRead } from "../domain/steps"
import { readoutBox, ReadoutRow } from "./Readout"
import { OperationFigure } from "./OperationFigure"
import { Icon } from "../visuals"

export function Operators(p: View) {
  const { c } = p,
    ctx = untrack(c.context),
    { m, l, phase } = ctx
  const step = untrack(c.step)
  const ops = graphFor(m, l, step, phase)
  const layout = (layoutData as unknown as Record<string, Layout>)[layoutKey(ops)]
  const readout = isRead(step) && !m.hy4 && !m.gated && !ops.some((op) => op.id === "attnres")
  const multi = m.streams > 1
  const box = (i: number) =>
    readout ? readoutBox(ops[i].id, multi) : { x: layout.nodes[i][0], y: layout.nodes[i][1], ...size }
  const flow = createMemo(() => {
    if (step.id !== "attn" || l.draft) return
    const lab = c.route.lab
    const arch = spineArchForScene(lab?.scene ?? sceneForLayer(l))
    return buildArchSpec(arch, m, l, !lab?.free, phase)
  })
  const preferred = () => {
    const spec = flow()
    if (spec && c.route.path === 1) {
      const focus = moduleStage(spec, 1, undefined, c.route.token + 1)
      if (focus !== null) {
        const local = spec.steps[focus].opIds.find((id) => ops.some((node) => node.id === id))
        if (local) return local
      }
    }
    return {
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
  }
  const fusion = createMemo(() => (c.route.tab === 2 ? operatorFusion(m, l, step.id) : undefined))
  const active = createMemo(() => {
    const selected = ops.find((n) => n.id === c.route.op)
    if (selected) return selected
    const fallback = preferred()
    return ops.find((n) => n.id === fallback) ?? ops[ops.length - 1]
  })
  const formula = () =>
    step.id === "memory" &&
    !l.ple &&
    !c.route.mask &&
    (m.hy4 ? ["offset", "update"] : ["gate", "update"]).includes(active().id)
      ? maskedMemoryFormula(!!m.hy4)
      : nodeFormula(active(), multi)
  const role = () => nodeRole(active())
  const note = () => nodeNote(m, l, step, active())
  const position = () => (c.route.lab ? c.route.lab.contextLen - 1 : c.route.token)
  const producer = createMemo(() => inputProducer(m, l, step, active(), phase))
  const stage = createMemo(() => flow()?.steps.findIndex((s) => s.opIds.includes(active().id)) ?? -1)
  const focusPath = (layer = l) => {
    const focus = flow()?.steps[stage()]
    return focus ? modulePath(m, layer, focus.id) : c.route.path
  }
  const sourceHref = (index: number) => {
    const owner = m.layers[index]
    const target = initial(m, owner, "decode", step.id === "taps" ? "read" : "attn", position())
    if (target.step === "attn") target.path = focusPath(owner)
    return href(target)
  }
  const implementationHref = () => {
    const op = active().id
    return href({
      ...(c.route.view === "module" ? c.route : initial(m, l, phase, step.id, position())),
      op: "",
      group: c.route.group,
      path: step.id === "attn" ? focusPath() : 0,
      tab: 2,
      sourceOp: op,
    })
  }
  const symbols = () => (step.part === "csa" ? shapeSymbols(active().outputs.out) : "")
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
  function focusActive() {
    const { x, y, width, height } = box(ops.indexOf(active()))
    controls?.focusBox(x, y, width, height)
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
  useModal(
    () => dialog,
    (node) => node.querySelector<SVGGElement>('[aria-pressed="true"]')?.focus({ preventScroll: true }),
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
          "graphBar text-ui [&>span]:font-mono [&>span]:text-caption [&>span]:text-soft",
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
              const lab = c.route.lab
              if (lab) c.update({ op: "", lab: { ...lab, stage: stage() < 0 ? lab.stage : stage() } })
              else c.openLab(stage() < 0 ? undefined : stage())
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
            viewKey="operators"
            onInitialFit={(width) => {
              // Only explicit operator links start zoomed. Generic entry keeps the overview.
              if (width < 640 && !readout && c.route.op === active().id) focusActive()
            }}
            width={readout ? 584 : layout.width}
            height={readout ? (multi ? 382 : 210) : layout.height}
            controls={(v) => (controls = v)}
            toolbar={
              !readout && (
                <button
                  type="button"
                  class={cn(button, "h-8 border-0 px-2 text-primary")}
                  aria-label="聚焦当前算子"
                  title="聚焦当前算子"
                  onClick={focusActive}
                >
                  聚焦
                </button>
              )
            }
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
                  refX="8.5"
                  refY="5"
                  markerWidth="6.5"
                  markerHeight="6.5"
                  orient="auto"
                >
                  <path
                    d="M0.8 1.4L8.8 5L0.8 8.6L2.6 5Z"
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
                    class={related() ? "edge related" : "edge dimmed"}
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
                  class={`opDrawing ${readout ? "opBand" : "flowNode"} ${adjacent(op.id) ? "related" : ""} ${fusion()?.members.includes(op.id) ? "mapped" : ""}`}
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
                      unitOffset={usesOffsetNorm(m)}
                      local={!!op.inputs.h}
                    />
                  ) : (
                    <OperationFigure c={c} ctx={ctx} op={op} />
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
          <div
            data-node-role={role()}
            class="opEquation my-3 min-h-[124px] min-w-0 border-b border-line-subtle pb-3"
          >
            <div class="flex flex-wrap items-center justify-between gap-1">
              <h4 class="text-caption font-semibold text-soft">{roleLabels[role()]}</h4>
              {active().sourceLayer !== undefined && (
                <a
                  class={cn(button, "jumpSource py-1 text-primary")}
                  href={sourceHref(active().sourceLayer!)}
                >
                  查看来源 L{active().sourceLayer} <Icon name="link" />
                </a>
              )}
            </div>
            <Show when={formula()}>
              {(tex) => (
                <div class="my-1 scroll-surface overflow-x-auto py-2 text-center">
                  <Formula tex={tex()} />
                </div>
              )}
            </Show>
            <Show when={note()}>
              {(text) => <p class="mt-1.5 text-caption leading-relaxed text-body">{text()}</p>}
            </Show>
            <Show when={producer()}>
              {(target) => (
                <a
                  class="mt-1 inline-flex max-w-full items-center gap-1 py-1.5 text-caption font-medium text-primary hover:underline"
                  data-producer={target().op.id}
                  href={href({
                    ...initial(m, target().layer, phase, target().step.id, position()),
                    tab: 1,
                    op: target().op.id,
                  })}
                >
                  <span>
                    {active().id === "stored-blocks" ? "最近一次块缓存" : "追溯"} {label(target().layer)} ·{" "}
                    {target().step.name} · {target().op.name}
                  </span>
                  <Icon name="link" />
                </a>
              )}
            </Show>
            {m.candidate && ["blocks", "candidates"].includes(active().id) && (
              <p class="text-caption text-soft">
                至多 {m.candidate.blocks} 块，每块 {m.candidate.size} 条，共{" "}
                {m.candidate.blocks * m.candidate.size} 条。
              </p>
            )}
            <Show when={!formula() && !note()}>
              <p class="mt-2 text-caption text-soft">当前节点无独立计算公式，详见所属模块。</p>
            </Show>
          </div>
          <Show keyed when={fusion()}>
            {(info) => (
              <div class="implementation mt-3 border-t border-line pt-3 text-caption text-body">
                <b class="font-semibold text-ink">{info.label}</b>
                <p class={cn(paragraph, "mt-2 mb-1.5 text-caption")}>{info.text}</p>
                {info.members.length > 0 && <small class="text-soft">虚线标出可参与融合的逻辑算子。</small>}
              </div>
            )}
          </Show>
          <Connections ops={ops} active={active()} select={select} />
          <a
            class="mt-3 inline-flex items-center gap-1 py-1.5 text-caption font-medium text-primary hover:underline"
            href={implementationHref()}
          >
            查看模块实现 <Icon name="link" />
          </a>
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
