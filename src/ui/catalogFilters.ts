import { createSignal, untrack } from "solid-js"

type Filters = { query: string; family: string; sort: string }

// Filters belong to this history entry, not to copied URLs or a new visit.
export function createCatalogFilters(page: "home" | "matrix") {
  const saved = history.state?.catalog
  const [filters, setFilters] = createSignal<Filters>(
    saved?.page === page ? saved.filters : { query: "", family: "", sort: "default" },
  )
  function update(patch: Partial<Filters>) {
    const next = { ...untrack(filters), ...patch }
    setFilters(next)
    history.replaceState({ ...history.state, catalog: { page, filters: next } }, "")
  }
  return { filters, update, reset: () => update({ query: "", family: "" }) }
}
