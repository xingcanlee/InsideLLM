import { createMemo, For, Show } from "solid-js"
import { ModuleLinks } from "./ModuleLinks"
import { initial } from "../domain/navigation"
import { modules, type Comparison } from "../domain/compareRoute"
import type { Entry } from "../domain/catalog"
import type { Column } from "../domain/comparison"
import { Rows } from "./CompareRows"

export function OperatorDiff(p: { columns: Column[]; diff: boolean; count: number; differences: number }) {
  return (
    <Show
      when={p.diff ? p.differences : p.count}
      fallback={
        <tbody>
          <tr>
            <td colspan={p.columns.length + 1} class="py-8 text-soft">
              <span class="sticky left-3.5 inline-block">
                {p.count ? "所选节点的输出和依赖一致。" : "所选层均无此模块。"}
              </span>
            </td>
          </tr>
        </tbody>
      }
    >
      <Rows columns={p.columns} diff={p.diff} />
    </Show>
  )
}

export function OperatorLinks(p: {
  entries: Entry[]
  state: Comparison
  onSelect: (id: string, layer: number) => void
}) {
  const name = () => modules[p.state.step as keyof typeof modules]
  return (
    <tbody
      data-operator-group=""
      tabindex="-1"
      aria-label={name() + "详情"}
      class="focus-visible:-outline-offset-2"
    >
      <tr>
        <th scope="row">{name()}详情</th>
        <For each={p.entries}>
          {(e, i) => {
            const layer = () => e.m.layers[p.state.items[i()].layer]
            const target = createMemo(() => initial(e.m, layer(), "decode", p.state.step))
            const available = e.m.layers.find((l) => l.memory || l.ple)
            return (
              <td>
                <Show
                  when={target().step === p.state.step}
                  fallback={
                    <Show when={available} fallback="无记忆模块">
                      {(l) => (
                        <button
                          class="text-primary hover:underline"
                          onClick={() => p.onSelect(e.m.id, l().index)}
                        >
                          切至 L{l().index} · {l().ple ? "PLE" : "Engram"}
                        </button>
                      )}
                    </Show>
                  }
                >
                  <ModuleLinks route={target()} label={e.label + " L" + layer().index + " " + name()} />
                </Show>
              </td>
            )
          }}
        </For>
      </tr>
    </tbody>
  )
}
