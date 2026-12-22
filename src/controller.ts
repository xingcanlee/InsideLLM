import { createEffect, createMemo, createSignal, createStore, onCleanup } from "solid-js"
import catalog from "./generated/catalog.json"
import { exampleExperts, label, nameOf, type Model, type Layer, type Phase } from "./domain/model"
import { href, initial, parseRoute, parseScenario, type Route } from "./domain/navigation"
import { stepsFor, type StepId } from "./domain/steps"
import { defaults } from "./domain/fusion"

export const models = catalog.models as Model[]
export function createExplorer() {
  const [route, change] = createStore(parseRoute(models, location.hash))
  const [scenario, setScenario] = createStore(parseScenario(location.hash))
  const [playing, setPlaying] = createSignal(false)
  const [sheet, setSheet] = createSignal(false)
  const [status, message] = createSignal("")
  const compact = matchMedia("(max-width: 960px)")
  let timer: ReturnType<typeof setInterval> | undefined
  const model = createMemo(() => models.find((m) => m.id === route.model)!)
  const layer = createMemo(() => (route.draft ? model().draft : model().layers)[route.layer])
  const context = createMemo(() => {
    const m = model(),
      l = layer(),
      phase = route.phase
    return { m, l, phase, steps: stepsFor(m, l, phase) }
  })
  const index = createMemo(() =>
    Math.max(
      0,
      context().steps.findIndex((s) => s.id === route.step),
    ),
  )
  const step = createMemo(() => context().steps[index()])
  const selected = createMemo(() => exampleExperts(layer(), route.token))

  const stop = () => {
    clearInterval(timer)
    setPlaying(false)
  }
  const close = () => setSheet(false)
  function update(patch: Partial<Route>) {
    stop()
    change((r) => Object.assign(r, patch))
  }
  function show(id: StepId, inspect = false, patch: Partial<Route> = {}) {
    update({ step: id, op: "", ...patch })
    setSheet(compact.matches && inspect)
  }
  function move(by: number) {
    const next = context().steps[index() + by]
    if (next) show(next.id)
  }
  function play() {
    if (playing()) return stop()
    const steps = context().steps
    if (steps.length === 1) return show(steps[0].id, true)
    close()
    setPlaying(true)
    change((r) => {
      r.tab = 0
      r.op = ""
      if (index() === steps.length - 1) r.step = steps[0].id
    })
    timer = setInterval(() => {
      const next = index() + 1
      if (next >= steps.length - 1) stop()
      if (steps[next])
        change((r) => {
          r.step = steps[next].id
        })
    }, 2200)
  }
  function apply(next: Route, push = false) {
    stop()
    close()
    if (push && href(route, scenario) !== href(next, scenario))
      history.pushState(null, "", href(next, scenario))
    change(() => next)
  }
  function jump(l: Layer, id?: StepId, m = model(), phase: Phase = route.phase) {
    const target = initial(m, l, phase, id, route.token)
    if (m === model()) {
      Object.assign(target, { stream: route.stream, gram: route.gram, slot: route.slot })
      if (phase !== route.phase || route.step === target.step) target.tab = route.tab
      if (route.step === "attn" && target.step === "attn" && l.attention === layer().attention)
        target.path = route.path
    }
    apply(target, true)
  }
  function token(q: number) {
    if (!Number.isSafeInteger(q) || q < 0 || q >= model().context) return
    update({ token: q, expert: exampleExperts(layer(), q)[0] ?? 0 })
  }
  const reset = () => {
    setScenario(() => ({ ...defaults }))
    apply(initial(model(), layer(), route.phase))
  }
  function restore() {
    setScenario(() => parseScenario(location.hash))
    apply(parseRoute(models, location.hash))
  }
  window.addEventListener("hashchange", restore)
  compact.addEventListener("change", close)
  const key = (e: KeyboardEvent) => {
    if (e.key === "Escape") {
      stop()
      close()
    }
  }
  window.addEventListener("keydown", key)
  onCleanup(() => {
    clearInterval(timer)
    window.removeEventListener("hashchange", restore)
    window.removeEventListener("keydown", key)
    compact.removeEventListener("change", close)
  })
  createEffect(
    () => href(route, scenario),
    (url) => {
      if (location.hash !== url) history.replaceState(null, "", url)
    },
  )
  createEffect(
    () => label(layer()) + " · " + nameOf(model()) + " · LLMInside",
    (title) => {
      document.title = title
    },
  )
  async function copy() {
    try {
      await navigator.clipboard.writeText(location.href)
      message("链接已复制")
    } catch {
      message("请复制地址栏中的完整链接")
    }
    setTimeout(() => message(""), 2200)
  }
  return {
    route,
    model,
    layer,
    index,
    step,
    context,
    scenario,
    setScenario,
    selected,
    playing,
    sheet,
    status,
    show,
    move,
    play,
    stop,
    close,
    update,
    jump,
    token,
    reset,
    copy,
  }
}
export type Controller = ReturnType<typeof createExplorer>
export type Context = ReturnType<Controller["context"]>
export type View = { c: Controller; ctx: Context }
