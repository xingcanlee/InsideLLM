import {
  computeBlocks,
  computeCompression,
  computeCSA2,
  computeDelta,
  computeDense,
  computeDSA,
  computeMLA,
  computeOnlineSoftmax,
  computeRoPE,
  computeSWA,
  fmtNum,
  texFactor,
  texNum,
  type RoPEResult,
  TOKEN_WORDS,
  type Cell,
} from "./math.ts"
import type { LabLesson, LabState } from "./scenes.ts"

export type Series = {
  name: string
  cells: Cell[]
  labels?: readonly string[]
  probabilities?: boolean
  comparison?: { cells: Cell[]; note: string }
}
type Result = { note: string; rows: Series[]; conclusion: string }

const series = (name: string, cells: Cell[], labels?: readonly string[]): Series => ({ name, cells, labels })
function probabilities(name: string, cells: Cell[], labels: readonly string[]): Series {
  return { ...series(name, cells, labels), probabilities: true }
}
const positions = (ids: number[]) => ids.map((i) => "T" + i)
function rotation(input: [number, number], rotated: [number, number], theta: number): Cell[] {
  const [x, y] = input.map((n) => texNum(n))
  const angle = texNum(theta)
  const terms = [`${x}\\cos(${angle}) - ${y}\\sin(${angle})`, `${x}\\sin(${angle}) + ${y}\\cos(${angle})`]
  return rotated.map((v, i) => ({ v, id: String(i), src: [], tex: `${terms[i]} \\approx ${texNum(v, 4)}` }))
}
function rotatedDot(d: RoPEResult): Cell {
  const factors = d.qRot.map((n, i) => `${texFactor(n, 4)}\\times ${texFactor(d.kRot[i], 4)}`)
  return {
    id: `dot-${d.queryPos}`,
    v: d.dotProduct,
    src: [],
    tex: String.raw`\begin{aligned}&${factors[0]}\\&{}+${factors[1]}\\&\approx ${texNum(d.dotProduct, 4)}\end{aligned}`,
  }
}
const error = (v: number) => (v < 1e-12 ? "小于 10⁻¹²" : fmtNum(v, 6))
function joint(win: Cell[], sink: Cell, long: Cell[] = [], longLabel = "全局 ") {
  return probabilities(
    "联合概率",
    [...long, ...win, sink],
    [...long.map((_, i) => longLabel + (i + 1)), ...win.map((_, i) => "窗口 " + (i + 1)), "Sink"],
  )
}

// Small fixed inputs isolate one effect at a time. Never mix these sample sizes
// with the catalog's layer shapes or memory estimates.
export function experiment(s: LabState, lesson: LabLesson): Result {
  const { query, head, sinkBias, decode } = s,
    { l, m, overlays } = lesson
  const row = decode ? 0 : query
  switch (s.scene) {
    case "dense":
    case "heads": {
      const heads = s.scene === "heads"
      const d = computeDense({
        query,
        head,
        decode,
        scaled: s.scaled,
        rope: s.rope,
        kvGroups: heads && s.sharedKV ? 1 : 2,
      })
      const labels = TOKEN_WORDS.slice(0, d.prob[row].length)
      const note = `${decode ? "Decode 只计算当前 Q" : "Prefill 屏蔽当前位置右侧 Token"}。每头 4 维，${s.scaled ? "点积除以 2" : "直接使用点积"}。`
      const scores = series("打分 · 头 " + head, d.score[row], labels)
      const weights = probabilities("概率 · 头 " + head, d.prob[row], labels)
      const output = series("加权输出 · 头 " + head, d.out[row])
      if (heads) {
        const other = d.heads[1 - head]
        return {
          note: note + "切换共享时只替换头 1 的 K 和 V。",
          rows: [
            scores,
            weights,
            probabilities("概率 · 头 " + (1 - head), other.prob[row], labels),
            output,
            series("加权输出 · 头 " + (1 - head), other.out[row]),
          ],
          conclusion: `2 个 Q 头使用 ${d.kvGroups} 个 KV 头，每个位置缓存 ${2 * d.kvGroups * 4} 个元素。${s.sharedKV ? "两头共用 K、V，各自的 Q 仍独立。" : ""}`,
        }
      }

      const peak = d.prob[row].reduce((best, cell, i) => (cell.v > d.prob[row][best].v ? i : best), 0)
      const alternative = s.scaled ? d.unscaledProb : d.scaledProb
      const percent = (cell: Cell) => fmtNum(100 * cell.v, 1) + "%"
      const blocks = computeOnlineSoftmax(d.score[row], d.v, 2)
      const online = blocks[blocks.length - 1].out
      const diff = Math.max(...online.map((c, i) => Math.abs(c.v - d.out[row][i].v)))
      output.comparison = {
        cells: online,
        note: `每两列一块，共 ${blocks.length} 块。分块输出与整行输出的最大绝对误差${error(diff)}。`,
      }
      return {
        note: note + "点击加权输出可对照整行与分块算式。",
        rows: [scores, weights, output],
        conclusion:
          query === 0
            ? `只有「${labels[0]}」可见，缩放前后的注意力权重均为 100%。`
            : `「${labels[query]}」对「${labels[peak]}」的注意力权重最高，当前为 ${percent(d.prob[row][peak])}，${s.scaled ? "关闭" : "开启"}缩放后为 ${percent(alternative[row][peak])}。`,
      }
    }
    case "rope": {
      const args = { queryPos: query, keyPos: s.keyPos, freqIdx: s.freqIdx }
      const a = computeRoPE(args),
        b = computeRoPE({ ...args, queryPos: query + 1, keyPos: s.keyPos + 1 })
      return {
        note: `角频率 ${a.freq} rad / 位置。将 Q 和 K 的位置同时加 1，比较旋转前后的内积。`,
        rows: [
          series("旋转 Q", rotation(a.qVec, a.qRot, a.thetaM), ["x", "y"]),
          series("旋转 K", rotation(a.kVec, a.kRot, a.thetaN), ["x", "y"]),
          series("旋转后点积", [rotatedDot(a), rotatedDot(b)], ["当前位置", "同时平移 +1"]),
        ],
        conclusion: `相对角 ${fmtNum(a.relTheta)} rad，平移前后点积差${error(Math.abs(a.dotProduct - b.dotProduct))}。`,
      }
    }
    case "mla": {
      const d = computeMLA({
        query,
        head,
        decode,
        absorb: decode,
        noPE: overlays.noPE,
        coupledRope: s.coupledRope && !overlays.noPE,
      })
      return {
        note: d.coupledRope
          ? "反例将 RoPE 耦合到内容 Key。对照展开路径和直接吸收权重的结果。"
          : "对照展开 K、V 与在 Latent 空间计算的路径。两种次序应得到相同输出。",
        rows: [
          probabilities(d.coupledRope ? "展开路径概率" : "两路相同概率", d.prob[row], TOKEN_WORDS),
          series("展开输出", d.outExpand[row]),
          series("吸收输出", d.outAbsorb[row]),
        ],
        conclusion: `${decode ? "当前行" : "全部查询行"}最大绝对误差${error(d.maxAbsorbDiff)}。`,
      }
    }
    case "delta": {
      const d = computeDelta(s)[query]
      return {
        note: "每一步先衰减旧状态，再用预测误差更新 4 × 4 状态矩阵。选择不同位置观察累计结果。",
        rows: [
          series("衰减系数", d.decay.flat()),
          series("预测误差", d.err.flat()),
          series("新状态首行", d.state[0]),
          series("加权输出", d.out.flat()),
        ],
        conclusion: `本步更新率 β = ${fmtNum(d.beta.v)}。${s.channelDecay ? "每个通道有独立的衰减系数。" : "一个衰减系数作用于全部通道。"}`,
      }
    }
    case "dsa": {
      const d = computeDSA({
        query,
        layerIdx: l.index,
        noPE: overlays.noPE,
        reuseSource: null,
        inLoop: false,
        indexPool: false,
        gatedMLA: false,
      })
      const h = d.heads[head]
      return {
        note: "基础 DSA 示例。Indexer 选分数最高的两个可见位置，主 Q 只对这些位置重新打分。省略跨层复用、池化和循环分支。",
        rows: [
          series("索引分数", d.scores[0], TOKEN_WORDS),
          probabilities("主注意力", h.prob[0], positions(d.topIds)),
          series("加权输出", h.out[0]),
        ],
        conclusion: "读取 " + positions(d.topIds).join("、") + "。切换主 Q 头可保持索引集合不变。",
      }
    }
    case "blocks": {
      const qsa = l.attention === "QSA"
      const d = computeBlocks({ query, mode: qsa ? "qsa" : "msa", outputGate: false })
      const h = d.heads[head]
      return {
        note: qsa
          ? "QSA 示例。每两个 Token 压缩为一个索引 Key，最多选两个完整块，末尾未满块直接保留。"
          : "MSA 示例。每块两个 Token，取块内最高分，选择一个历史块和当前块。",
        rows: [
          ...(d.blockScores[0].length
            ? [
                series(
                  "块分数",
                  d.blockScores[0],
                  d.blocks.map((b) => "B" + b.blockIdx),
                ),
              ]
            : []),
          probabilities("展开后概率", h.prob[0], positions(d.expandedIds)),
          series("加权输出", h.out[0]),
        ],
        conclusion: `选中块 ${d.selectedBlocks.map((i) => "B" + i).join("、") || "无"}，读取 ${positions(d.expandedIds).join("、")}。`,
      }
    }
    case "swa": {
      const d = computeSWA({ query, contextLen: TOKEN_WORDS.length, windowSize: 4, sinkBias })
      return {
        note: "4-Slot 滑窗从位置 0 开始，写满后循环覆盖。窗口分数是固定示例输入，调整 Sink 偏置可观察权重如何分配。",
        rows: [
          series("示例打分", d.joint.winScores[0], positions(d.joint.tokenIds)),
          probabilities(
            "联合概率",
            [...d.joint.winProb[0], d.joint.sinkProb],
            [...positions(d.joint.tokenIds), "Sink"],
          ),
        ],
        conclusion: `写入 Slot ${d.ringSlot}${d.overwritten === null ? "，尚未覆盖旧位置" : "，覆盖 T" + d.overwritten}。可见 T${d.start} 至 T${d.end}。`,
      }
    }
    case "compression": {
      const hca = l.attention === "HCA"
      const d = computeCompression({
        query,
        mode: hca ? "hca" : "csa",
        meanPool: s.meanPool,
        sinkBias,
        layerIdx: l.index,
      })
      return {
        note: `两个独立实验。先对 4 行输入做逐通道池化。再用固定的 4 个压缩条目${hca ? "全部参与注意力" : "选出得分最高的两个"}，与窗口和 Sink 联合归一化。`,
        rows: [
          probabilities(
            "首通道权重",
            d.pooling.weights.map((r) => r[0]),
            positions([0, 1, 2, 3]),
          ),
          series("池化输出", d.pooling.pooled[0]),
          ...(!hca
            ? [
                series(
                  "索引分数",
                  d.indexProj.scores[0],
                  d.slots.map((slot) => slot.label),
                ),
              ]
            : []),
          joint(d.joint.winProb[0], d.joint.sinkProb, d.joint.longProb[0], "压缩 "),
        ],
        conclusion:
          "压缩条目依次为 " +
          d.indexProj.topSlots.map((i) => d.slots[i].label).join("、") +
          "。Sink 占 " +
          fmtNum(100 * d.joint.sinkProb.v, 1) +
          "%。",
      }
    }
    case "csa2": {
      const source = m.candidate?.source
      const example =
        source === undefined
          ? undefined
          : m.layers.find((t) => t.candidates === source && t.selection !== t.index)
      const d = computeCSA2({
        query,
        ratio: l.ratio,
        ownerLayer: source ?? l.index,
        reindexLayer: example?.selection ?? null,
        currentLayer: example?.index ?? l.index,
        sinkBias,
      })
      return {
        note: "候选池 Reindex 的独立示例。8 个位置每两个一块，选两个块组成候选池。对比 Reindex 与复用时，同一组位置在不同主 Q 下的概率。",
        rows: [
          series("块内最高分", d.blockMax[0], ["B0", "B1", "B2", "B3"]),
          probabilities("Reindex · 仅全局", d.reindexMainProb[0], positions(d.reindexTop2)),
          probabilities("复用 · 仅全局", d.reuseMainProb[0], positions(d.reuseTop2)),
          joint(d.joint.winProb[0], d.joint.sinkProb, d.joint.longProb[0]),
        ],
        conclusion: `源层选 ${positions(d.ownerTop2).join("、")}，候选池含 ${positions(d.candidatePool).join("、")}，Reindex 后选 ${positions(d.reindexTop2).join("、")}。`,
      }
    }
  }
}
