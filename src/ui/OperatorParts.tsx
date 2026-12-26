import { For } from "solid-js"
import { size, type Layout, type Op } from "../domain/graph"
import { inputRole, type RepeatGroup } from "../domain/mechanisms/operators"
import { Formula, Value } from "./Formula"
import { Icon } from "../visuals"

export function GroupBoundary(p: { group: RepeatGroup; layout: Layout; ops: Op[] }) {
  const points = p.ops.flatMap((op, i) => (p.group.members.includes(op.id) ? [p.layout.nodes[i]] : []))
  const xs = points.map(([x]) => x),
    ys = points.map(([, y]) => y)
  const x = Math.min(...xs) - 9,
    y = Math.min(...ys) - 38
  const w = Math.max(...xs) + size.width + 9 - x,
    h = Math.max(...ys) + size.height + 10 - y
  return (
    <g pointer-events="none" class="repeatGroup">
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={6}
        fill="var(--wash)"
        fill-opacity=".42"
        stroke="var(--mark)"
        stroke-dasharray="5 4"
      />
      <text x={x + 16} y={y + 24} class="sectionTitle" fill="var(--accent)">
        {p.group.label}
      </text>
      <foreignObject x={x + 150} y={y + 5} width="68" height="28">
        <Formula tex={`\\times ${p.group.count}`} />
      </foreignObject>
    </g>
  )
}

type Connection = { op: Op; role?: string; shape: string }
function ConnectionList(p: { links: Connection[]; select: (id: string) => void; incoming?: boolean }) {
  return (
    <>
      {p.links.length > 0 && (
        <div class="mt-5">
          <h4 class="mb-2 text-caption font-semibold tracking-[0.02em] text-soft">
            {p.incoming ? "上游输入" : "下游算子"}
          </h4>
          <div class="divide-y divide-line-subtle/80 border-y border-line-subtle">
            <For each={p.links}>
              {(link) => (
                <button
                  class="flex w-full items-center gap-2.5 px-2 py-2.5 text-left text-ui text-body hover:bg-wash/70 focus-visible:bg-wash/70 focus-visible:-outline-offset-2 [&>svg]:shrink-0 [&>svg]:text-accent"
                  onClick={() => p.select(link.op.id)}
                >
                  {p.incoming && (
                    <span class="rotate-180 text-accent">
                      <Icon name="arrow" />
                    </span>
                  )}
                  <span class="min-w-0 flex-1 font-medium text-ink">
                    {link.op.name}
                    {link.role && (
                      <small class="mt-0.5 block text-caption font-normal text-soft">{link.role}</small>
                    )}
                  </span>
                  <span class="shrink-0 font-mono text-caption text-body tabular-nums">
                    <Value text={link.shape} />
                  </span>
                  {!p.incoming && <Icon name="arrow" />}
                </button>
              )}
            </For>
          </div>
        </div>
      )}
    </>
  )
}

export function Connections(p: { active: Op; ops: Op[]; select: (id: string) => void }) {
  const incoming = () =>
    Object.entries(p.active.inputs).map(([key, port]) => {
      const op = p.ops.find((n) => n.id === port.node)!
      return { op, role: inputRole(p.active, key, port), shape: port.shape }
    })
  const outgoing = () =>
    p.ops
      .filter((op) => Object.values(op.inputs).some((port) => port.node === p.active.id))
      .map((op) => ({ op, shape: op.outputs.out }))
  return (
    <>
      <ConnectionList incoming links={incoming()} select={p.select} />
      <ConnectionList links={outgoing()} select={p.select} />
    </>
  )
}
