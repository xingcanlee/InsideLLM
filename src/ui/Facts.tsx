import { For } from "solid-js"
import type { Rows } from "../domain/steps"
import { Value } from "./Formula"

export function Facts(p: { rows: Rows }) {
  return (
    <dl class="font-sans text-ui font-normal">
      <For each={p.rows}>
        {(pair) => (
          <div class="flex items-baseline justify-between gap-3 border-b border-line-subtle/80 py-2 last:border-b-0">
            <dt class="text-soft">{pair[0]}</dt>
            <dd class="min-w-0 text-right font-medium wrap-anywhere text-ink tabular-nums">
              <Value text={pair[1]} />
            </dd>
          </div>
        )}
      </For>
    </dl>
  )
}
