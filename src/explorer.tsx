import { createEffect, Show } from "solid-js"
import { createExplorer, models, type Controller, type View } from "./controller"
import { label, nameOf, pressed, role, tracks, type Layer } from "./domain/model"
import { Icon } from "./visuals"
import { LayerPicker } from "./ui/LayerPicker"
import { Spine, Cards } from "./ui/LayerView"
import { Inspector } from "./ui/Inspector"
import { Operators } from "./ui/Operators"

function Switcher(p: { c: Controller }) {
  const c = p.c
  return (
    <header>
      <div class="bar wrap">
        <div class="logo flex items-center gap-2">
          <svg width="28" height="30" viewBox="0 0 32 32" aria-hidden="true">
            {tracks.map((i) => (
              <path
                d={`M1 ${14 + i * 5}C15 ${14 + i * 5} 14 ${3 + i * 5} 31 ${3 + i * 5}`}
                stroke="var(--primary)"
                stroke-width="3"
                fill="none"
              />
            ))}
          </svg>
          LLMInside
        </div>
        <select
          class="modelName"
          aria-label="选择模型"
          value={c.route.model}
          onChange={(e) => {
            const m = models.find((v) => v.id === e.currentTarget.value)!
            c.jump(m.layers[m.id === "dsv41" ? 14 : 0], undefined, m)
          }}
        >
          {["deepseek-ai", "Qwen"].map((org) => (
            <optgroup label={org === "Qwen" ? "Qwen" : "DeepSeek"}>
              {models
                .filter((m) => m.name.startsWith(org))
                .map((m) => (
                  <option value={m.id}>{nameOf(m)}</option>
                ))}
            </optgroup>
          ))}
        </select>
        <div class="controls flex items-center gap-1">
          <button title="复制当前视图链接" aria-label="复制链接" onClick={c.copy}>
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="1.8"
            >
              <rect x="8" y="8" width="13" height="13" rx="2" />
              <path d="M15 5V4Q15 2 13 2H4Q2 2 2 4V13Q2 15 4 15H5" />
            </svg>
          </button>
          <button title="重置本层" aria-label="重置" onClick={c.reset}>
            <Icon name="reset" />
          </button>
          <button aria-label="上一步" disabled={c.index() === 0} onClick={() => c.move(-1)}>
            <Icon name="back" />
          </button>
          <span>
            {c.index() + 1} / {c.context().steps.length}
          </span>
          <button
            aria-label="下一步"
            disabled={c.index() === c.context().steps.length - 1}
            onClick={() => c.move(1)}
          >
            <Icon name="next" />
          </button>
          <button class="play" onClick={c.play}>
            <Icon name={c.playing() ? "pause" : "play"} />
            {c.playing() ? "暂停演示" : c.context().steps.length === 1 ? "查看步骤" : "逐步演示"}
          </button>
        </div>
      </div>
    </header>
  )
}

function Navigator(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route
  const list = l.draft ? m.draft : m.layers
  const samples = () => Math.min(m.context - 4, Math.floor(r.token / 4) * 4)
  const pick = (layer: Layer) => c.jump(layer, layer.draft === l.draft ? r.step : undefined)
  let strip!: HTMLDivElement
  createEffect(
    () => l,
    () => {
      const chosen = strip.querySelector("button[aria-pressed=true]") as HTMLElement
      if (chosen) strip.scrollLeft = chosen.offsetLeft - strip.clientWidth / 2
    },
  )
  return (
    <>
      <div class="context">
        <div class="layerPicker">
          <button aria-label="上一层" disabled={!l.index} onClick={() => pick(list[l.index - 1])}>
            <Icon name="back" />
          </button>
          <LayerPicker {...p} />
          <button
            aria-label="下一层"
            disabled={l.index === list.length - 1}
            onClick={() => pick(list[l.index + 1])}
          >
            <Icon name="next" />
          </button>
        </div>
        <span class="contextNote">
          {list.length} {l.draft ? "stages" : "layers"} <em>·</em> {m.streams}{" "}
          {m.streams > 1 ? "streams" : "stream"} <em>·</em> d = {m.dim}
        </span>
        <div class="phase">
          {(["prefill", "decode"] as const).map((mode) => (
            <button aria-pressed={pressed(phase === mode)} onClick={() => c.jump(l, r.step, m, mode)}>
              {mode === "decode" ? "Decode" : "Prefill"}
            </button>
          ))}
        </div>
        <div class="samples">
          <span>示例 Token</span>
          <input
            aria-label="Token 位置"
            type="number"
            min="0"
            max={m.context - 1}
            value={r.token}
            onChange={(e) => {
              const el = e.currentTarget
              if (el.validity.valid && el.value !== "") c.token(el.valueAsNumber)
              else el.value = String(r.token)
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") e.currentTarget.blur()
            }}
          />
          {tracks.map((i) => (
            <button aria-pressed={pressed(samples() + i === r.token)} onClick={() => c.token(samples() + i)}>
              {samples() + i}
            </button>
          ))}
        </div>
      </div>
      <div class="layerBar">
        <div class="strip" ref={strip} role="group" aria-label="层导航">
          {list.map((t) => (
            <button
              aria-label={label(t)}
              title={`${label(t)} · ${t.memory ? "Engram · " : ""}${t.attention} · ${role(t)}`}
              class={t.memory ? "memory" : t.attention.toLowerCase()}
              aria-pressed={pressed(t === l)}
              onClick={() => pick(t)}
            >
              {t.index}
            </button>
          ))}
        </div>
        {m.spark && (
          <button
            class="draftSwitch"
            onClick={() => (l.draft ? c.jump(m.layers[m.spark!.targets[0]], "read") : c.jump(m.draft[0]))}
          >
            {l.draft ? "主干层" : "DSpark"} <Icon name="next" />
          </button>
        )}
        <button class="graphSwitch" onClick={() => c.update({ op: "root" })}>
          <Icon name="expand" /> 算子图
        </button>
      </div>
    </>
  )
}

function MainView(p: View) {
  const c = p.c,
    { l, m } = p.ctx
  let panel!: HTMLDivElement
  createEffect(
    () => c.sheet(),
    (open) => {
      if (!open) return
      const target = document.activeElement as HTMLElement
      const behind = document.querySelectorAll<HTMLElement>(
        ".explorer > header,.context,.layerBar,.spine,.cards",
      )
      behind.forEach((node) => {
        node.inert = true
      })
      panel.querySelector<HTMLButtonElement>("nav button[aria-pressed=true]")?.focus()
      return () => {
        behind.forEach((node) => {
          node.inert = false
        })
        if (!c.route.op) target?.focus({ preventScroll: true })
      }
    },
  )
  return (
    <main class="wrap">
      <Navigator {...p} />
      <div class={`workspace ${m.streams === 1 ? "single" : ""} ${l.draft ? "sparkView" : ""}`} ref={panel}>
        <Spine {...p} />
        <Cards {...p} />
        {c.sheet() && <button class="scrim" aria-label="关闭" onClick={c.close} />}
        <Inspector {...p} />
      </div>
      <footer>
        <span>哈希、注意力命中与路由为示意 · 未运行推理</span>
        <span>
          {label(l)}　/　{nameOf(m)}
        </span>
      </footer>
      <Show keyed when={c.route.op ? c.step() : null}>
        {(_step) => <Operators {...p} />}
      </Show>
    </main>
  )
}

export function Explorer() {
  const c = createExplorer()
  return (
    <div class="explorer" data-play={c.playing() ? "on" : "off"}>
      <Switcher c={c} />
      <Show when={c.context()} keyed>
        {(ctx) => <MainView c={c} ctx={ctx} />}
      </Show>
      {c.status() && <output class="toast">{c.status()}</output>}
    </div>
  )
}
