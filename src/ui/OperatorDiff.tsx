import { createMemo, Show } from "solid-js"
import { operatorColumn } from "../domain/operatorColumn"
import type { Entry } from "../domain/catalog"
import type { Comparison } from "../domain/compareRoute"
import { compareColumns } from "../domain/comparison"
import { Rows } from "./CompareRows"

export function OperatorDiff(p: { entries: Entry[]; state: Comparison }) {
  const columns = createMemo(() =>
    p.entries.map((e, i) => operatorColumn(e, p.state.items[i].layer, p.state.step)),
  )
  const changes = createMemo(() => compareColumns(columns()).flatMap((g) => g.rows))
  return (
    <Show
      when={changes().some((r) => !p.state.diff || r.different)}
      fallback={
        <tbody>
          <tr class="groupRow">
            <th scope="rowgroup" colspan={p.entries.length + 1}>
              <span class="sticky left-3.5 inline-block">逻辑节点 · 输出与上游</span>
            </th>
          </tr>
          <tr>
            <td colspan={p.entries.length + 1} class="py-8 text-center text-soft">
              {changes().length ? "所选节点的输出和依赖一致。" : "所选层均无此模块。"}
            </td>
          </tr>
        </tbody>
      }
    >
      <Rows columns={columns()} diff={p.state.diff} />
    </Show>
  )
}
