import { createSignal } from "solid-js"

export type Scheme = "light" | "dark"
const KEY = "color-scheme"

function readStored(): Scheme | null {
  try {
    const v = localStorage.getItem(KEY)
    return v === "light" || v === "dark" ? v : null
  } catch {
    return null
  }
}

function systemScheme(): Scheme {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"
}

function applyMeta(value: Scheme | null) {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]')
  if (meta) meta.content = value ?? "light dark"
  if (value) document.documentElement.dataset.theme = value
  else delete document.documentElement.dataset.theme
}

export function createTheme() {
  const [override, setOverride] = createSignal<Scheme | null>(readStored())
  const [system, setSystem] = createSignal<Scheme>(systemScheme())

  const mql = window.matchMedia("(prefers-color-scheme: dark)")
  const onMedia = (e: MediaQueryListEvent) => setSystem(e.matches ? "dark" : "light")
  mql.addEventListener("change", onMedia)

  const onStorage = (e: StorageEvent) => {
    if (e.key !== KEY) return
    const next = readStored()
    setOverride(next)
    applyMeta(next)
  }
  window.addEventListener("storage", onStorage)

  const resolved = (): Scheme => override() ?? system()

  function toggle() {
    const target: Scheme = resolved() === "dark" ? "light" : "dark"
    const next: Scheme | null = target === system() ? null : target
    setOverride(next)
    applyMeta(next)
    try {
      if (next) localStorage.setItem(KEY, next)
      else localStorage.removeItem(KEY)
    } catch {
      // Theme still applies in memory when storage is unavailable.
    }
  }

  const cleanup = () => {
    mql.removeEventListener("change", onMedia)
    window.removeEventListener("storage", onStorage)
  }

  return { resolved, override, toggle, cleanup }
}
