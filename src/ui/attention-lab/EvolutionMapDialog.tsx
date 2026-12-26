import { For, Show, createEffect, createMemo } from "solid-js"
import {
  SCENES,
  SCENE_MAP,
  sceneForLayer,
  type SceneId,
  type SceneMeta,
} from "../../domain/attention-lab/scenes"
import { models } from "../../domain/catalog"
import { nameOf, type Model } from "../../domain/model"
import { Icon } from "../../visuals"
import { badge, cn, dialogHeader, dialogStyle, iconButton } from "../styles"

function SceneMotif(p: { id: SceneId }) {
  const attn = "var(--color-mech-attn)"
  const attnPale = "var(--color-mech-attn-pale)"
  const lin = "var(--color-mech-linear)"
  const linPale = "var(--color-mech-linear-pale)"
  const eng = "var(--color-mech-draft)"
  const draft = "var(--color-mech-draft)"
  const pool = "var(--color-mech-linear)"
  const empty = "var(--color-matrix-empty)"

  switch (p.id) {
    case "dense":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" aria-hidden="true">
          {[0, 1, 2, 3].map((r) =>
            [0, 1, 2, 3, 4, 5].map((c) => (
              <rect
                x={6 + c * 6}
                y={2 + r * 6}
                width="4.8"
                height="4.8"
                rx="1"
                fill={c <= r + 2 ? (c === r + 2 ? attn : attnPale) : empty}
              />
            )),
          )}
        </svg>
      )
    case "rope":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" fill="none" aria-hidden="true">
          <circle cx="15" cy="14" r="9.5" stroke={attnPale} stroke-width="1.6" />
          <path d="M15 14 L22 9" stroke={attn} stroke-width="1.8" stroke-linecap="round" />
          <path d="M15 14 L19 21" stroke={eng} stroke-width="1.6" stroke-linecap="round" />
          <circle cx="34" cy="14" r="9.5" stroke={attnPale} stroke-width="1.6" />
          <path d="M34 14 L39 7" stroke={attn} stroke-width="1.8" stroke-linecap="round" />
          <path d="M34 14 L27 17" stroke={eng} stroke-width="1.6" stroke-linecap="round" />
        </svg>
      )
    case "heads":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" fill="none" aria-hidden="true">
          {[3, 9.5, 16, 22.5].map((y, i) => (
            <>
              <rect x="3" y={y} width="12" height="4" rx="1" fill={attn} />
              <path
                d={`M16 ${y + 2} C23 ${y + 2}, 25 ${i < 2 ? 8 : 20}, 32 ${i < 2 ? 8 : 20}`}
                stroke={attnPale}
                stroke-width="1.4"
              />
            </>
          ))}
          <rect x="33" y="4" width="12" height="8" rx="1.5" fill={lin} />
          <rect x="33" y="16" width="12" height="8" rx="1.5" fill={lin} />
        </svg>
      )
    case "mla":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" fill="none" aria-hidden="true">
          <rect x="3" y="3" width="8" height="22" rx="1.5" fill={attnPale} />
          <path d="M12 5 L20 10 M12 23 L20 18" stroke={attn} stroke-width="1.3" />
          <rect x="20" y="9" width="8" height="10" rx="1.5" fill={eng} />
          <path d="M29 10 L36 5 M29 18 L36 23" stroke={attn} stroke-width="1.3" />
          <rect x="37" y="3" width="8" height="10" rx="1.5" fill={attn} />
          <rect x="37" y="15" width="8" height="10" rx="1.5" fill={lin} />
        </svg>
      )
    case "swa":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" aria-hidden="true">
          {[0, 1, 2, 3].map((r) =>
            [0, 1, 2, 3, 4, 5].map((c) => {
              const inWin = c <= r + 2 && c >= r + 1
              const sink = c === 0
              return (
                <rect
                  x={6 + c * 6}
                  y={2 + r * 6}
                  width="4.8"
                  height="4.8"
                  rx="1"
                  fill={inWin ? lin : sink ? draft : empty}
                />
              )
            }),
          )}
        </svg>
      )
    case "dsa":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" aria-hidden="true">
          {[0, 1, 2, 3, 4, 5].map((c) => (
            <rect
              x={6 + c * 6}
              y="2"
              width="4.8"
              height="4.5"
              rx="1"
              fill={c === 1 || c === 4 || c === 5 ? draft : empty}
            />
          ))}
          {[1, 2, 3].map((r) =>
            [0, 1, 2, 3, 4, 5].map((c) => {
              const hit = c <= r + 2 && (c === r + 2 || (r + c) % 3 === 0)
              return (
                <rect x={6 + c * 6} y={3 + r * 6} width="4.8" height="4.8" rx="1" fill={hit ? attn : empty} />
              )
            }),
          )}
        </svg>
      )
    case "blocks":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" aria-hidden="true">
          {[0, 1].map((br) =>
            [0, 1, 2].map((bc) => {
              const active = bc <= br + 1 && (bc === br + 1 || bc === 0)
              return (
                <rect
                  x={5 + bc * 13}
                  y={3 + br * 11.5}
                  width="11"
                  height="9.5"
                  rx="2"
                  fill={active ? (bc === br + 1 ? attn : pool) : empty}
                />
              )
            }),
          )}
        </svg>
      )
    case "compression":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" fill="none" aria-hidden="true">
          {[0, 1, 2, 3, 4, 5].map((c) => (
            <rect x={4 + c * 6.8} y="3" width="5.2" height="7" rx="1" fill={attnPale} />
          ))}
          <path d="M10 11 V15 H23 V11 M31 11 V15 H42 V11" stroke={attn} stroke-width="1.3" />
          <rect x="9" y="17" width="13" height="7.5" rx="1.5" fill={attn} />
          <rect x="27" y="17" width="13" height="7.5" rx="1.5" fill={lin} />
        </svg>
      )
    case "csa2":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" fill="none" aria-hidden="true">
          {[0, 1, 2].map((r) =>
            [0, 1, 2, 3, 4, 5].map((c) => (
              <rect
                x={6 + c * 6}
                y={2 + r * 5.2}
                width="4.6"
                height="4.2"
                rx="0.9"
                fill={c <= r + 3 && (c >= r + 1 || c === 0) ? attn : empty}
              />
            )),
          )}
          <rect x="6" y="20" width="16" height="5" rx="1.2" fill={pool} />
          <rect x="25" y="20" width="16" height="5" rx="1.2" fill={draft} />
        </svg>
      )
    case "delta":
      return (
        <svg width="48" height="28" viewBox="0 0 48 28" fill="none" aria-hidden="true">
          <rect x="4" y="5" width="14" height="18" rx="2" fill={linPale} stroke={lin} stroke-width="1.2" />
          <path d="M20 14 H28 M25 11 L28 14 L25 17" stroke={lin} stroke-width="1.6" stroke-linecap="round" />
          <rect x="30" y="5" width="14" height="18" rx="2" fill={lin} />
        </svg>
      )
  }
}

const GROUPS: { title: string; ids: SceneId[]; accent: string }[] = [
  {
    title: "经典基座",
    ids: ["dense", "rope"],
    accent: "var(--color-mech-attn)",
  },
  {
    title: "显式 KV · 五维瘦身",
    ids: ["heads", "mla", "swa", "dsa", "blocks", "compression", "csa2"],
    accent: "var(--color-mech-draft)",
  },
  {
    title: "固定状态 · 线性递归",
    ids: ["delta"],
    accent: "var(--color-mech-linear)",
  },
]

const CARD_COPY: Record<SceneId, { code: string; name: string; dim: string; tagline: string }> = {
  dense: { code: "MHA", name: "标准多头", dim: "基线", tagline: "每头独享完整 K / V 缓存" },
  rope: { code: "RoPE", name: "旋转位置", dim: "位置", tagline: "用向量旋转编码相对距离" },
  heads: { code: "GQA", name: "分组查询", dim: "头维度", tagline: "多个 Q 头共享同一组 KV" },
  mla: { code: "MLA", name: "潜变量", dim: "通道", tagline: "KV 合并压成低秩潜变量" },
  swa: { code: "SWA", name: "滑动窗口", dim: "窗口", tagline: "仅保留最近定长窗口词元" },
  dsa: { code: "DSA", name: "动态稀疏", dim: "选择", tagline: "轻量索引只挑 Top-K 读取" },
  blocks: { code: "MSA/QSA", name: "块稀疏", dim: "分块", tagline: "按固定块粗筛再精确打分" },
  compression: { code: "CSA/HCA", name: "压缩稀疏", dim: "序列", tagline: "远距压缩 + 近距无损滑窗" },
  csa2: { code: "CSA2", name: "跨层共享", dim: "跨层", tagline: "源层写一次，多层复用候选池" },
  delta: { code: "GDN/KDA", name: "线性递归", dim: "状态", tagline: "历史折叠为固定状态矩阵" },
}

export function EvolutionMapDialog(p: {
  open: boolean
  activeScene: SceneId
  boundModel: Model | null
  onSelectScene: (scene: SceneId) => void
  onBindModel: (m: Model, layerIdx: number) => void
  onClose: () => void
}) {
  let dialog!: HTMLDialogElement
  let backdropPress = false

  function outside(e: MouseEvent) {
    const b = dialog.getBoundingClientRect()
    return (
      e.target === dialog &&
      (e.clientX < b.left || e.clientX >= b.right || e.clientY < b.top || e.clientY >= b.bottom)
    )
  }

  createEffect(
    () => p.open,
    (open) => {
      if (!dialog) return
      if (open && !dialog.open) dialog.showModal()
      else if (!open && dialog.open) dialog.close()
    },
  )

  const boundScenes = createMemo(() => {
    const set = new Set<SceneId>()
    const m = p.boundModel
    if (!m) return set
    for (const l of m.layers) {
      set.add(sceneForLayer(l))
    }
    return set
  })

  const hybridShortcuts = createMemo(() => {
    const items: {
      model: Model
      title: string
      desc: string
      pairs: { label: string; layerIdx: number; attn: string }[]
    }[] = []
    const qwen35 = models.find((m) => m.id === "qwen35-moe")
    if (qwen35) {
      const gdn = qwen35.layers.find((l) => l.attention === "GDN")
      const gqa = qwen35.layers.find((l) => l.attention === "GQA")
      if (gdn && gqa) {
        items.push({
          model: qwen35,
          title: `${nameOf(qwen35)} (GDN + GQA)`,
          desc: "每 4 层交替 3 层 GDN 线性递归 + 1 层 GQA 全局检索",
          pairs: [
            { label: `L${gdn.index} · GDN`, layerIdx: gdn.index, attn: "GDN" },
            { label: `L${gqa.index} · GQA`, layerIdx: gqa.index, attn: "GQA" },
          ],
        })
      }
    }
    const kimi31 = models.find((m) => m.id === "kimi-k31-pro")
    if (kimi31) {
      const kda = kimi31.layers.find((l) => l.attention === "KDA")
      const dsa = kimi31.layers.find((l) => l.attention === "DSA")
      if (kda && dsa) {
        items.push({
          model: kimi31,
          title: `${nameOf(kimi31)} (KDA + DSA)`,
          desc: "细粒度通道衰减 KDA 与稀疏索引 DSA 协同工作",
          pairs: [
            { label: `L${kda.index} · KDA`, layerIdx: kda.index, attn: "KDA" },
            { label: `L${dsa.index} · DSA`, layerIdx: dsa.index, attn: "DSA" },
          ],
        })
      }
    }
    return items
  })

  function pickScene(id: SceneId) {
    p.onSelectScene(id)
    p.onClose()
  }

  function pickHybrid(m: Model, layerIdx: number) {
    p.onBindModel(m, layerIdx)
    p.onClose()
  }

  return (
    <dialog
      ref={dialog}
      aria-label="注意力演进地图"
      class={cn(dialogStyle, "max-h-[88dvh] w-[min(920px,95vw)]")}
      onPointerDown={(e) => {
        backdropPress = e.button === 0 && outside(e)
      }}
      onClick={(e) => {
        if (backdropPress && outside(e)) p.onClose()
        backdropPress = false
      }}
      onCancel={(e) => {
        e.preventDefault()
        p.onClose()
      }}
    >
      <div class={dialogHeader}>
        <span class="text-primary">
          <Icon name="layers" />
        </span>
        <b>注意力机制地图</b>
        <span class="hidden text-caption text-soft sm:inline">共 {SCENES.length} 种机制 · 点击切换</span>
        <button type="button" class={cn(iconButton, "ml-auto")} aria-label="关闭演进地图" onClick={p.onClose}>
          <Icon name="close" />
        </button>
      </div>

      <div class="scroll-surface max-h-[calc(88dvh-54px)] space-y-4 overflow-y-auto overscroll-contain p-5 max-sm:p-3">
        <For each={GROUPS}>
          {(group) => {
            const list = () => group.ids.map((id) => SCENE_MAP[id]).filter((s): s is SceneMeta => Boolean(s))
            return (
              <section>
                <div class="mb-2.5 flex items-center gap-2">
                  <span
                    class="size-2 shrink-0 rounded-full"
                    style={{ "background-color": group.accent }}
                    aria-hidden="true"
                  />
                  <h3 class="text-caption font-semibold tracking-wide text-body">{group.title}</h3>
                </div>

                <div class="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                  <For each={list()}>
                    {(scene) => {
                      const active = () => scene.id === p.activeScene
                      const usedByModel = () => boundScenes().has(scene.id)
                      const copy = () => CARD_COPY[scene.id]
                      return (
                        <button
                          type="button"
                          onClick={() => pickScene(scene.id)}
                          class={cn(
                            "group flex items-center gap-3 rounded-lg border px-3 py-2.5 text-left transition-[border-color,background-color] duration-150 ease-out",
                            active()
                              ? "border-primary bg-primary-soft/60 ring-2 ring-primary/15"
                              : "border-line bg-surface-subtle/35 hover:border-line-strong hover:bg-surface-hover/60",
                          )}
                        >
                          <div class="shrink-0 rounded-lg border border-line-subtle bg-paper p-1.5 shadow-2xs">
                            <SceneMotif id={scene.id} />
                          </div>
                          <div class="min-w-0 flex-1">
                            <div class="flex items-center justify-between gap-1.5">
                              <div class="flex min-w-0 items-baseline gap-1.5 truncate">
                                <span class="font-mono text-ui font-bold text-ink group-hover:text-primary">
                                  {copy().code}
                                </span>
                                <span class="truncate text-caption font-medium text-body">{copy().name}</span>
                              </div>
                              <Show
                                when={usedByModel()}
                                fallback={<span class={cn(badge, "shrink-0 text-[11px]")}>{copy().dim}</span>}
                              >
                                <span class="inline-flex shrink-0 items-center rounded-md border border-primary-border bg-primary-soft px-1.5 py-0.5 text-[11px] font-medium text-primary">
                                  当前模型
                                </span>
                              </Show>
                            </div>
                            <p class="mt-1 text-caption text-soft">{copy().tagline}</p>
                          </div>
                        </button>
                      )
                    }}
                  </For>
                </div>
              </section>
            )
          }}
        </For>

        <Show when={hybridShortcuts().length > 0}>
          <section class="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-line-subtle bg-surface-subtle/40 px-3.5 py-2.5">
            <span class="text-caption font-semibold text-body">混合架构示例</span>
            <For each={hybridShortcuts()}>
              {(item) => (
                <div class="flex flex-wrap items-center gap-1.5">
                  <span class="text-caption text-soft">{nameOf(item.model)}</span>
                  <For each={item.pairs}>
                    {(pair) => (
                      <button
                        type="button"
                        class="inline-flex items-center rounded-md border border-line bg-paper px-2 py-0.5 font-mono text-[11px] font-medium text-ink transition-colors hover:border-primary hover:bg-primary-soft hover:text-primary"
                        onClick={() => pickHybrid(item.model, pair.layerIdx)}
                      >
                        {pair.label}
                      </button>
                    )}
                  </For>
                </div>
              )}
            </For>
          </section>
        </Show>
      </div>
    </dialog>
  )
}
