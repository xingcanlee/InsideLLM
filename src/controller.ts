import {
  buildLesson,
  defaultLabState,
  defaultModelForScene,
  SCENE_MAP,
  sceneForLayer,
  stageIndexForOp,
  type LabState,
  type SceneId,
} from "./domain/attention-lab/scenes"
import { compareHref, type Comparison } from "./domain/compareRoute"
import { createEffect, createMemo, createSignal, createStore, onCleanup } from "solid-js"
import { models } from "./domain/catalog"
import { exampleExperts, label, nameOf, type Layer, type Model, type Phase } from "./domain/model"
import { regions } from "./domain/regions"
import { href, initial, parseRoute, parseScenario, type Route } from "./domain/navigation"
import { stepsFor, type StepId } from "./domain/steps"

export { models }
export function createExplorer() {
  const [route, change] = createStore(parseRoute(models, location.hash))
  const [scenario, setScenario] = createStore(parseScenario(location.hash))
  const [expanded, setExpanded] = createSignal(false)
  const [highlight, setHighlight] = createSignal("全部")
  const [status, message] = createSignal("")
  let returnRoute: Route | null = null
  let timeout: ReturnType<typeof setTimeout>
  function notify(text: string) {
    clearTimeout(timeout)
    message(text)
    timeout = setTimeout(() => message(""), 2600)
  }
  onCleanup(() => clearTimeout(timeout))
  const model = createMemo(() => models.find((m) => m.id === route.model)!)
  const layer = createMemo(() => (route.draft ? model().draft : model().layers)[route.layer])
  const context = createMemo(() => {
    const m = model(),
      l = layer(),
      phase = route.phase
    return { m, l, phase, steps: stepsFor(m, l, phase) }
  })
  const step = createMemo(() => context().steps.find((s) => s.id === route.step) ?? context().steps[0])
  const selected = createMemo(() => exampleExperts(layer(), route.token))

  function update(patch: Partial<Route>) {
    change((r) => Object.assign(r, patch))
  }
  function show(id: StepId, patch: Partial<Route> = {}) {
    apply(
      { ...route, view: "module", step: id, tab: route.step === id ? route.tab : 0, op: "", ...patch },
      route.view !== "module" || route.step !== id,
    )
  }
  function home() {
    setHighlight("全部")
    const m = model()
    apply({ ...initial(m, m.layers[0]), view: "home" }, true)
  }
  function overview(m = model()) {
    if (m !== model()) setHighlight("全部")
    const target = initial(m, m.layers[0])
    if (m === model() && route.view !== "model" && regions(m).length) target.focus = route.layer
    apply({ ...target, view: "model" }, true)
  }
  function compare(comparison: Comparison, push = true) {
    setHighlight("全部")
    apply(parseRoute(models, compareHref(comparison)), push)
  }
  function apply(next: Route, push = false) {
    if (next.view !== "lab") returnRoute = null
    if (
      route.view !== next.view ||
      route.layer !== next.layer ||
      route.step !== next.step ||
      route.model !== next.model ||
      route.phase !== next.phase ||
      route.draft !== next.draft ||
      route.lab?.scene !== next.lab?.scene
    )
      message("")
    if (next.view !== "module" || route.model !== next.model) setExpanded(false)
    if (route.view !== next.view) window.scrollTo(0, 0)
    if (push && href(route, scenario) !== href(next, scenario))
      history.pushState(null, "", href(next, scenario))
    change(() => next)
  }
  function openLab(target?: string, stage?: number) {
    if (route.view !== "lab") returnRoute = { ...route, op: "" }
    if (target && Object.hasOwn(SCENE_MAP, target)) {
      const scene = target as SceneId
      const { m, l } = defaultModelForScene(models, scene)
      const lab = defaultLabState(scene, m, l, true)
      if (stage !== undefined) lab.stage = stage
      apply({ ...initial(m, l, "decode", "attn"), view: "lab", lab, op: "" }, true)
      return
    }
    if ((route.view === "layer" || route.view === "module") && !layer().draft) {
      const m = model(),
        l = layer(),
        scene = sceneForLayer(l)
      const lab = defaultLabState(scene, m, l, false)
      if (target) lab.stage = stageIndexForOp(buildLesson(m, l, scene), target)
      else if (stage !== undefined) lab.stage = stage
      apply({ ...initial(m, l, "decode", "attn"), view: "lab", lab, op: "" }, true)
      return
    }
    const scene: SceneId = "dense"
    const { m, l } = defaultModelForScene(models, scene)
    const lab = defaultLabState(scene, m, l, true)
    if (stage !== undefined) lab.stage = stage
    apply({ ...initial(m, l, "decode", "attn"), view: "lab", lab, op: "" }, true)
  }
  function patchLab(patch: Partial<LabState>) {
    if (!route.lab) return
    update({ lab: { ...route.lab, ...patch } })
  }
  function bindLab(m: Model, layerIdx: number) {
    const idx = Math.max(0, Math.min(m.layers.length - 1, Math.floor(layerIdx)))
    const l = m.layers[idx]
    const scene = sceneForLayer(l)
    const lab = defaultLabState(scene, m, l, false)
    apply({ ...initial(m, l, "decode", "attn"), view: "lab", lab, op: "" }, true)
  }
  function unbindLab(scene?: SceneId) {
    const targetScene = scene ?? route.lab?.scene ?? "dense"
    const { m, l } = defaultModelForScene(models, targetScene)
    const lab = defaultLabState(targetScene, m, l, true)
    apply({ ...initial(m, l, "decode", "attn"), view: "lab", lab, op: "" }, true)
  }
  function leaveLab() {
    if (returnRoute && returnRoute.view !== "lab") {
      const prev = returnRoute
      returnRoute = null
      apply(prev, true)
      return
    }
    overview()
  }
  function jump(l: Layer, id?: StepId, m = model(), phase: Phase = route.phase) {
    const target = initial(m, l, phase, id)
    const skipped = id && target.step !== id && target.phase === "prefill" ? step().name : null
    apply(target, true)
    if (skipped) notify(`${skipped} 仅在 Decode 执行，Prefill 只写入上下文缓存`)
  }
  function selectLayer(target: Layer) {
    if (route.view !== "module") return jump(target)
    if (target === layer()) return
    const phase = target.draft ? route.phase : "decode"
    if (stepsFor(model(), target, phase).some((s) => s.id === route.step)) return jump(target, route.step)
    const missing = step().name
    jump(target)
    notify(`${label(target)} 没有 ${missing}，已切换到层图`)
  }
  function token(q: number) {
    if (!Number.isSafeInteger(q) || q < 0 || q >= model().context) return
    update({ token: q, expert: exampleExperts(layer(), q)[0] ?? 0 })
  }
  function restore() {
    setHighlight("全部")
    setScenario(() => parseScenario(location.hash))
    apply(parseRoute(models, location.hash))
  }
  window.addEventListener("hashchange", restore)
  onCleanup(() => window.removeEventListener("hashchange", restore))
  createEffect(
    () => href(route, scenario),
    (url) => {
      if (location.hash !== url) history.replaceState(null, "", url)
    },
  )
  createEffect(
    () =>
      route.view === "home"
        ? "LLMInside · 交互式大模型架构与算子浏览器"
        : route.view === "lab" && route.lab
          ? SCENE_MAP[route.lab.scene].title +
            (route.lab.free ? " / Attention 原理" : " / " + label(layer()) + " · " + nameOf(model())) +
            " / LLMInside"
          : route.comparison
            ? "架构对比 / LLMInside"
            : (route.view === "model" ? "模型全景" : label(layer())) +
              " / " +
              nameOf(model()) +
              " / LLMInside",
    (title) => {
      document.title = title
    },
  )
  async function copy() {
    try {
      await navigator.clipboard.writeText(location.href)
      notify("链接已复制")
    } catch {
      notify("请复制地址栏中的完整链接")
    }
  }
  return {
    route,
    model,
    layer,
    step,
    context,
    scenario,
    setScenario,
    selected,
    expanded,
    setExpanded,
    selectLayer,
    status,
    highlight,
    setHighlight,
    show,
    update,
    home,
    overview,
    jump,
    compare,
    openLab,
    patchLab,
    bindLab,
    unbindLab,
    leaveLab,
    token,
    copy,
  }
}
export type Controller = ReturnType<typeof createExplorer>
export type Context = ReturnType<Controller["context"]>
export type View = { c: Controller; ctx: Context }
