import { createMemo, For, Show, lazy } from "solid-js"
import { compareColumns, type Column } from "../domain/comparison"

const Value = lazy(() => import("./Formula"), { export: "Value" })

export function SourcePath(p: { path: string; class?: string }) {
  const parts = () => p.path.split(/(?<=[._])/)
  return (
    <code class={p.class}>
      <For each={parts()}>
        {(part, i) => (
          <>
            {i() > 0 && <wbr />}
            {part}
          </>
        )}
      </For>
    </code>
  )
}

export function Rows(p: { columns: Column[]; diff: boolean; sources?: boolean }) {
  const groups = createMemo(() =>
    compareColumns(p.columns)
      .map((g) => ({ ...g, rows: g.rows.filter((r) => !p.diff || r.different) }))
      .filter((g) => g.rows.length),
  )
  return (
    <For each={groups()}>
      {(g) => (
        <tbody>
          <tr class="groupRow">
            <th scope="rowgroup" colspan={p.columns.length + 1}>
              <span class="sticky left-3.5 inline-block">{g.group}</span>
            </th>
          </tr>
          <For each={g.rows}>
            {(row) => (
              <tr data-field={row.name}>
                <th scope="row">{row.name}</th>
                <For each={row.cells}>
                  {(cell, i) => (
                    <td class={row.changes[i()] ? "changed" : ""} title={cell.hint}>
                      <Show when={cell.href} fallback={cell.text}>
                        {(href) => <a href={href()}>{cell.text} ↗</a>}
                      </Show>
                      {cell.shape && (
                        <div>
                          <Value text={cell.shape} />
                        </div>
                      )}
                      {cell.note && <span class="ml-2 text-caption font-normal text-soft">{cell.note}</span>}
                      {p.sources && cell.source && (
                        <SourcePath
                          path={cell.source}
                          class="mt-1 block font-mono text-caption [overflow-wrap:break-word] text-faint"
                        />
                      )}
                    </td>
                  )}
                </For>
              </tr>
            )}
          </For>
        </tbody>
      )}
    </For>
  )
}
