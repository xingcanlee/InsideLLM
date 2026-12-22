import { createMemo, createSignal, For } from "solid-js"
import { label, nameOf, pressed, role, type Layer } from "../domain/model"
import type { View } from "../controller"
import { Icon } from "../visuals"

export function LayerPicker(p: View) {
  const { m, l } = p.ctx
  const [filter, setFilter] = createSignal("全部")
  const [query, setQuery] = createSignal("")
  let dialog!: HTMLDialogElement
  const items = [...m.layers, ...m.draft].map((layer) => {
    const tags = [layer.attention, layer.experts ? "MoE" : "Dense", m.streams > 1 ? "mHC" : "Residual"]
    if (layer.memory) tags.push("Engram")
    if (layer.draft) tags.push("DSpark")
    if (layer.hash) tags.push("Hash")
    if (layer.attention === "CSA2") {
      if (layer.kv === layer.index) tags.push("KV 源")
      if (layer.selection === layer.index) tags.push("索引源")
      if (layer.selection === layer.index && layer.kv !== layer.index) tags.push("重选")
    }
    if (!layer.draft && m.spark?.targets.includes(layer.index)) tags.push("DSpark 输入")
    return { layer, tags, text: [label(layer), role(layer), ...tags].join(" ").toLowerCase() }
  })
  const filters = ["全部", ...new Set(items.flatMap((item) => item.tags))]
  const matches = createMemo(() =>
    items.filter(
      (item) =>
        (filter() === "全部" || item.tags.includes(filter())) &&
        item.text.includes(query().trim().toLowerCase()),
    ),
  )
  function choose(target: Layer) {
    const f = filter()
    const id =
      f === "Engram"
        ? "memory"
        : f === "mHC" || f === "Residual" || f === "DSpark 输入"
          ? "read"
          : ["MoE", "Hash", "Dense"].includes(f)
            ? "ffn"
            : f === "DSpark"
              ? undefined
              : f === "全部"
                ? p.c.route.step
                : "attn"
    dialog.close()
    p.c.jump(target, id)
  }
  function open() {
    p.c.stop()
    setFilter("全部")
    setQuery("")
    dialog.showModal()
  }
  return (
    <>
      <h1>
        <button class="pickLayer" aria-label="按机制选择层" onClick={open}>
          {l.draft ? "Stage " : "Layer "}
          {l.index}
          <Icon name="next" />
        </button>
      </h1>
      <dialog ref={dialog} class="pickerDialog" aria-label="按机制选择层">
        <div class="graphBar">
          <b>{nameOf(m)}</b>
          <button aria-label="关闭选层" onClick={() => dialog.close()}>
            <Icon name="close" />
          </button>
        </div>
        <div class="pickerBody">
          <input
            type="search"
            aria-label="搜索层或机制"
            value={query()}
            placeholder="搜索层号、机制、角色"
            onInput={(e) => setQuery(e.currentTarget.value)}
          />
          <div class="filterList">
            {filters.map((f) => (
              <button aria-pressed={pressed(filter() === f)} onClick={() => setFilter(f)}>
                {f}
              </button>
            ))}
          </div>
          <p>匹配 {matches().length} 项 · 从 0 开始编号</p>
          <div class="pickList">
            <For each={matches()} fallback={<p>未找到对应层，请调整关键词或筛选条件。</p>}>
              {(item) => (
                <button aria-pressed={pressed(item.layer === l)} onClick={() => choose(item.layer)}>
                  <b>{label(item.layer)}</b>
                  <span>
                    {item.layer.memory ? "Engram · " : ""}
                    {item.layer.attention} · {item.layer.experts ? "MoE" : "Dense"}
                  </span>
                  <small>{role(item.layer)}</small>
                </button>
              )}
            </For>
          </div>
        </div>
      </dialog>
    </>
  )
}
