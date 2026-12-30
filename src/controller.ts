import {
  defaultLabState,
  defaultModelForScene,
  SCENE_MAP,
  sceneForLayer,
  type LabState,
  type SceneId,
} from "./domain/attention-lab/scenes"
import { compareHref, type Comparison } from "./domain/compareRoute"
import { createEffect, createMemo, createSignal, createStore, isPending, onCleanup } from "solid-js"
import { models } from "./domain/catalog"
import { exampleExperts, inLoop, label, nameOf, type Layer, type Model, type Phase } from "./domain/model"
import { regions } from "./domain/regions"
import { href, initial, parseRoute, type Route } from "./domain/navigation"
import { stepsFor, type StepId } from "./domain/steps"

export { models }
export function createExplorer() {
  const [route, change] = createStore(parseRoute(models, location.hash))
  // The entry point belongs to the history entry, independent of the current baseline.
  const [comparisonBack, setComparisonBack] = createSignal<string | null>(
    history.state?.comparisonBack ?? null,
  )
  const comparisonModel = createMemo(() => models.find((m) => m.id === comparisonBack()))
  const [expanded, setExpanded] = createSignal(false)
  const [highlight, setHighlight] = createSignal("全部")
  const [status, message] = createSignal("")
  // Only remember an explicit drill-down from a comparison, never a default model.
  const [comparisonOrigin, setComparisonOrigin] = createSignal<{
    hash: string
    model: string
    top: number
    left: number
    sources: boolean
  } | null>(null)
  function resumeComparison() {
    const origin = comparisonOrigin()
    if (!origin) return
    apply(parseRoute(models, origin.hash), true)
  }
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
    change((r) => {
      Object.assign(r, patch)
      if (r.tab !== 2) r.sourceOp = ""
    })
  }
  function show(id: StepId, patch: Partial<Route> = {}) {
    apply(
      {
        ...route,
        view: "module",
        step: id,
        tab: route.step === id ? route.tab : 0,
        op: "",
        sourceOp: "",
        ...patch,
      },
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
    if (m === model() && route.view !== "model" && regions(m).length)
      target.focus = reference()?.l.index ?? null
    apply({ ...target, view: "model" }, true)
  }
  function compare(comparison: Comparison, push = true) {
    setHighlight("全部")
    apply(parseRoute(models, compareHref(comparison)), push)
  }
  function apply(next: Route, push = false) {
    const origin = comparisonOrigin()
    if (
      origin &&
      (next.view === "home" ||
        (next.comparison ? compareHref(next.comparison) !== origin.hash : next.model !== origin.model))
    )
      setComparisonOrigin(null)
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
    if (push && href(route) !== href(next)) {
      if (next.comparison) {
        const back = route.comparison || origin ? comparisonBack() : (reference()?.m.id ?? null)
        setComparisonBack(back)
        history.pushState({ comparisonBack: back }, "", href(next))
      } else history.pushState(null, "", href(next))
    }
    change((r) => {
      if (!r.lab || !next.lab) return next
      // Keep subscribers to unchanged lesson controls intact on rebind and history restore.
      Object.assign(r.lab, next.lab)
      Object.assign(r, { ...next, lab: r.lab })
    })
  }
  // Home and free exploration have no user-selected reference model.
  function reference() {
    if (route.view === "home" || route.lab?.free || (route.comparison && !route.comparison.items.length))
      return null
    const m = model()
    const index =
      route.comparison?.items[0]?.layer ??
      (typeof route.focus === "number" ? route.focus : route.draft ? 0 : route.layer)
    return { m, l: m.layers[index] }
  }
  async function openLab(stage?: number) {
    const origin = { ...route, op: "" }
    const selection = route.draft ? null : reference()
    const scene = selection ? sceneForLayer(selection.l) : "dense"
    const { m, l } = selection ?? defaultModelForScene(models, scene)
    const lab = defaultLabState(scene, m, l, !selection)
    const target = initial(m, l, "decode", "attn")
    if (selection && route.view === "module" && route.step === "attn") {
      lab.contextLen = origin.token + 1
      if (l.attention === "GQA") target.group = origin.group
      if (stage === undefined) {
        const before = href(route)
        const { buildArchSpec, spineArchForScene, moduleStage } = await import("./ui/attention-lab/flow/spec")
        if (href(route) !== before) return
        const spec = buildArchSpec(spineArchForScene(scene), m, l, true, "decode")
        lab.stage = moduleStage(spec, origin.path, origin.sourceOp, lab.contextLen)
      }
    }
    if (stage !== undefined) lab.stage = stage
    if (origin.view !== "lab") returnRoute = origin
    apply({ ...target, view: "lab", lab }, true)
  }
  function patchLab(patch: Partial<LabState>) {
    if (!route.lab) return
    change((r) => {
      if (r.lab) Object.assign(r.lab, patch)
    })
  }
  function bindLab(m: Model, layerIdx: number) {
    const idx = Math.max(0, Math.min(m.layers.length - 1, Math.floor(layerIdx)))
    const l = m.layers[idx]
    const scene = sceneForLayer(l)
    const lab = defaultLabState(scene, m, l, false)
    const target = initial(m, l, "decode", "attn")
    if (route.lab && !route.lab.free) {
      lab.contextLen = Math.min(route.lab.contextLen, m.context)
      if (l.attention === layer().attention && inLoop(model(), layer()) === inLoop(m, l)) {
        lab.stage = route.lab.stage
        lab.decode = route.lab.decode
        if (l.attention === "GQA" && m.id === route.model) target.group = route.group
      }
    }
    apply({ ...target, view: "lab", lab }, true)
  }
  function unbindLab(scene?: SceneId) {
    const previous =
      route.lab && !route.lab.free && scene && scene !== route.lab.scene ? layer().attention : null
    const targetScene = scene ?? route.lab?.scene ?? "dense"
    const { m, l } = defaultModelForScene(models, targetScene)
    const lab = defaultLabState(targetScene, m, l, true)
    apply({ ...initial(m, l, "decode", "attn"), view: "lab", lab, op: "" }, true)
    if (previous) notify(`当前层采用 ${previous}，已切换至自由探索`)
  }
  function leaveLab() {
    if (returnRoute && returnRoute.view !== "lab") {
      const prev = returnRoute
      returnRoute = null
      apply(prev, true)
      return
    }
    if (route.lab?.free) home()
    else overview()
  }
  function jump(l: Layer, id?: StepId, m = model(), phase: Phase = route.phase) {
    const sameStep =
      route.view === "module" && route.model === m.id && route.step === id && route.draft === l.draft
    let position: number | undefined
    if (sameStep && (id === "attn" || id === "memory" || id === "ffn")) position = route.token
    const target = initial(m, l, phase, id, position)
    // In loop layers path 1 is the second pass, outside it selects the indexer.
    if (sameStep && id === "attn" && l.attention === layer().attention && inLoop(m, l) === inLoop(m, layer()))
      target.path = route.path
    if (sameStep && id === "attn" && l.attention === "GQA" && layer().attention === "GQA")
      target.group = route.group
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
  function token(q: number, path = route.path) {
    if (!Number.isSafeInteger(q) || q < 0 || q >= model().context) return
    update({ token: q, path, expert: exampleExperts(layer(), q)[0] ?? 0 })
  }
  function restore() {
    setHighlight("全部")
    const next = parseRoute(models, location.hash)
    if (next.comparison) setComparisonBack(history.state?.comparisonBack ?? null)
    apply(next)
  }
  window.addEventListener("hashchange", restore)
  onCleanup(() => window.removeEventListener("hashchange", restore))
  createEffect(
    () => href(route),
    (url) => {
      if (location.hash !== url) history.replaceState(history.state, "", url)
    },
  )
  createEffect(
    () =>
      route.view === "home"
        ? "InsideLLM · 大模型架构可视化"
        : route.view === "lab" && route.lab
          ? SCENE_MAP[route.lab.scene].title +
            (route.lab.free ? " / Attention 原理" : " / " + label(layer()) + " · " + nameOf(model())) +
            " / InsideLLM"
          : route.comparison
            ? "架构对比 / InsideLLM"
            : (route.view === "model" ? "模型全景" : label(layer())) +
              " / " +
              nameOf(model()) +
              " / InsideLLM",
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
    selected,
    expanded,
    setExpanded,
    selectLayer,
    status,
    pending: () => isPending(() => [route.view, route.op, route.lab?.experiment]),
    highlight,
    setHighlight,
    show,
    update,
    home,
    overview,
    jump,
    compare,
    comparisonModel,
    comparisonOrigin,
    setComparisonOrigin,
    resumeComparison,
    reference,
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
