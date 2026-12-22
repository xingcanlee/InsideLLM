import { createEffect, createSignal, For } from "solid-js"
import { graphFor, layoutKey, size, scope, type Layout } from "../domain/graph"
import { label, pressed } from "../domain/model"
import catalog from "../generated/catalog.json"
import type { View } from "../controller"
import { boundaries, gate } from "../domain/fusion"
import { Icon } from "../visuals"

export function Operators(p: View) {
  const { c } = p,
    { m, l, phase } = p.ctx
  const step = c.step()
  const ops = graphFor(m, l, step, phase)
  const layout = (catalog.layouts as unknown as Record<string, Layout>)[layoutKey(ops)]
  const preferred =
    step.id === "memory" ? "gate" : step.id === "attn" ? "q" : step.id === "ffn" ? "router" : ""
  const status = () => {
    if (c.route.tab !== 2 || l.draft || m.id !== "dsv41") return null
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
      text: verdict + " · " + found.reason,
      members: ["reduce", "norm", "post", "sum", "mix"],
    }
  }
  const active = () => ops.find((n) => n.id === c.route.op) ?? ops.find((n) => n.id === preferred) ?? ops[0]
  const edges = ops.flatMap((op) => Object.values(op.inputs).map((ref) => [ref.node, op.id]))
  const adjacent = (id: string) =>
    id !== active().id && edges.some((edge) => edge.includes(active().id) && edge.includes(id))
  const [zoom, setZoom] = createSignal(1)
  let dialog!: HTMLDialogElement, canvas!: HTMLDivElement
  function fit() {
    setZoom(Math.min(1, (canvas.clientWidth - 16) / layout.width))
  }
  createEffect(
    () => true,
    () => {
      dialog.showModal()
      if (canvas.clientWidth < 510) setZoom(0.88)
      else fit()
      const frame = requestAnimationFrame(() => {
        canvas
          .querySelector<HTMLElement>("[aria-pressed=true]")
          ?.scrollIntoView({ block: "nearest", inline: "center" })
      })
      return () => {
        cancelAnimationFrame(frame)
        dialog.close()
      }
    },
  )
  const close = () => c.update({ op: "" })
  function resize(by: number) {
    setZoom((z) => Math.max(0.35, Math.min(1.75, z + by)))
    requestAnimationFrame(() =>
      canvas
        .querySelector<HTMLElement>("[aria-pressed=true]")
        ?.scrollIntoView({ block: "nearest", inline: "center" }),
    )
  }
  function select(id: string, move = false) {
    c.update({ op: id })
    if (move)
      canvas
        .querySelector<HTMLElement>('[data-op="' + id + '"]')
        ?.scrollIntoView({ block: "nearest", inline: "center" })
  }
  return (
    <dialog
      class={`operatorDialog ${step.part}`}
      ref={dialog}
      aria-label="算子图"
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
    >
      <div class="graphBar">
        <b>
          {label(l)} · {step.name}
        </b>
        <button onClick={() => resize(-0.15)} aria-label="缩小">
          −
        </button>
        <button onClick={fit}>适应宽度</button>
        <button onClick={() => resize(0.15)} aria-label="放大">
          +
        </button>
        <button aria-label="关闭算子图" onClick={close}>
          <Icon name="close" />
        </button>
      </div>
      <div class="graphBody">
        <div class="canvas" ref={canvas}>
          <div
            style={{
              width: layout.width * zoom() + "px",
              height: layout.height * zoom() + "px",
              margin: "auto",
            }}
          >
            <div
              class="graph"
              style={{
                width: layout.width + "px",
                height: layout.height + "px",
                transform: `scale(${zoom()})`,
              }}
            >
              <svg width={layout.width} height={layout.height}>
                <defs>
                  <marker
                    id="tip"
                    viewBox="0 0 10 10"
                    refX="9"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto"
                  >
                    <path fill="#627792" d="M0 0L10 5L0 10Z" />
                  </marker>
                </defs>
                {layout.lines.map((line, i) => (
                  <path
                    class={edges[i].includes(active().id) ? "edge related" : "edge"}
                    d={line}
                    marker-end="url(#tip)"
                    fill="none"
                    stroke="#8193ac"
                    stroke-width="1.5"
                  />
                ))}
              </svg>
              {ops.map((op, i) => (
                <button
                  data-op={op.id}
                  class={
                    (adjacent(op.id) ? "related " : "") + (status()?.members.includes(op.id) ? "mapped" : "")
                  }
                  aria-pressed={pressed(active().id === op.id)}
                  onClick={() => select(op.id)}
                  style={{
                    left: layout.nodes[i][0] + "px",
                    top: layout.nodes[i][1] + "px",
                    height: size.height + "px",
                    width: size.width + "px",
                  }}
                >
                  <b>{op.name}</b>
                  <span>{op.outputs.out}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
        <section class="ports" aria-live="polite">
          <small>{scope(m, l, step)}</small>
          <h2>{active().name}</h2>
          <span>输出 · {active().outputs.out}</span>
          {active().sourceLayer !== undefined && (
            <button
              onClick={() => c.jump(m.layers[active().sourceLayer!], step.id === "taps" ? "read" : "attn")}
            >
              追到 L{active().sourceLayer} ↗
            </button>
          )}
          {status() && (
            <div class="implementation">
              <b>{status()!.label}</b>
              <p>{status()!.text}</p>
              <small>虚线为本子图中相关逻辑步骤，非内核执行记录。</small>
            </div>
          )}
          <h4>输入端口</h4>
          <For each={Object.entries(active().inputs)} fallback={<p>子图入口</p>}>
            {(pair) => (
              <button onClick={() => select(pair[1].node, true)}>
                {pair[0]} ← {pair[1].node} · {pair[1].shape}
              </button>
            )}
          </For>
          <h4>下游算子</h4>
          <For
            each={ops.filter((o) => Object.values(o.inputs).some((ref) => ref.node === active().id))}
            fallback={<p>子图出口</p>}
          >
            {(op) => <button onClick={() => select(op.id, true)}>{op.name} →</button>}
          </For>
          <p>逻辑子图 · N 为历史位置数，H 为头数，K 为可见键数。独立专家只画一份。</p>
        </section>
      </div>
    </dialog>
  )
}
