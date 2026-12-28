import type { Layout, Op } from "../src/domain/graph.ts"
import type { Step } from "../src/domain/steps.ts"

type Point = [number, number]
type Placement = { x: number; y: number; radius: number }

// Coordinates refer to the math, not the label underneath it. Keep connections
// tied to the graph's input ports so visual order never changes dependencies.
class Flow {
  places = new Map<string, Placement>()
  routes = new Map<string, Point[]>()
  readonly ops: Op[]
  readonly width: number
  height: number
  constructor(ops: Op[], width: number, height: number) {
    this.ops = ops
    this.width = width
    this.height = height
  }
  has(id: string) {
    return this.ops.some((op) => op.id === id)
  }
  put(id: string, x: number, y: number, radius = 48) {
    if (this.has(id)) this.places.set(id, { x, y, radius })
  }
  via(from: string, to: string, ...bends: Point[]) {
    this.routes.set(from + "-" + to, bends)
  }
  // Shared vertical trunk between two horizontal lanes.
  trunk(from: string, to: string, x: number) {
    const a = this.places.get(from),
      b = this.places.get(to)
    if (a && b) this.via(from, to, [x, a.y], [x, b.y])
  }
  rail(from: string, to: string, y: number) {
    const a = this.places.get(from),
      b = this.places.get(to)
    if (a && b) this.via(from, to, [a.x, y], [b.x, y])
  }
  offsets = new Map<string, number>()
  // Give separate inputs their own arrowheads at a shared target.
  inlet(from: string, to: string, offset: number) {
    this.offsets.set(from + "-" + to, offset)
  }
  line(from: string, to: string) {
    const a = this.places.get(from)!,
      b = this.places.get(to)!
    const via = this.routes.get(from + "-" + to)?.map(([x, y]): Point => [x, y]) ?? []
    const trim = (p: Placement, [x, y]: Point): Point => {
      if (p.y === y) return [p.x + Math.sign(x - p.x) * p.radius, y]
      if (p.x === x) return [x, p.y + (y > p.y ? (this.has("dispatch") ? 81 : 72) : -34)]
      throw Error("Missing bend " + from + " -> " + to)
    }
    const start = trim(a, via[0] ?? [b.x, b.y]),
      end = trim(b, via.at(-1) ?? [a.x, a.y])
    const offset = this.offsets.get(from + "-" + to)
    if (offset) {
      const last = via.at(-1) ?? start
      const axis = last[0] === end[0] ? 0 : 1
      if (via.length) last[axis] += offset
      else if (axis === 1) {
        const x = start[0] + (end[0] - start[0]) * 0.18
        via.push([x, start[1]], [x, end[1] + offset])
      }
      end[axis] += offset
    }
    return "M" + [start, ...via, end].map((p) => p.join(" ")).join("L")
  }
  finish(): Layout | undefined {
    if (this.places.size !== this.ops.length) return
    return {
      paper: true,
      width: this.width,
      height: this.height,
      nodes: this.ops.map((op) => {
        const { x, y } = this.places.get(op.id)!
        return [x - 80, y - 32]
      }),
      lines: this.ops.flatMap((op) => Object.values(op.inputs).map((port) => this.line(port.node, op.id))),
    }
  }
}

function write(ops: Op[]) {
  if (!ops.some((o) => o.id === "coeff")) {
    const f = new Flow(ops, 570, 233)
    f.put("x", 100, 48)
    f.put("block", 100, 155)
    f.put("sum", 456, 101, 20)
    f.trunk("x", "sum", 350)
    f.trunk("block", "sum", 350)
    f.inlet("x", "sum", -8)
    f.inlet("block", "sum", 8)
    return f
  }
  const f = new Flow(ops, 768, 521)
  f.put("x", 102, 44)
  f.put("coeff", 377, 44, 80)
  f.put("next", 665, 44)
  f.put("comb", 230, 177, 61)
  f.put("weight", 501, 177)
  f.put("block", 677, 177)
  f.put("mix", 230, 313, 75)
  f.put("post", 501, 313, 71)
  f.put("sum", 366, 446, 71)
  f.rail("coeff", "comb", 130)
  f.rail("coeff", "weight", 130)
  f.via("x", "mix", [102, 313])
  f.via("block", "post", [677, 313])
  f.via("mix", "sum", [230, 446])
  f.via("post", "sum", [501, 446])
  return f
}

function memory(ops: Op[]) {
  const f = new Flow(ops, 929, 522)
  f.put("hash", 100, 43, 66)
  f.put("table", 296, 43)
  f.put("flat", 488, 43, 66)
  f.put("kv", 842, 43, 59)
  f.put("x", 100, 177)
  f.put("key", 296, 177)

  f.put("value", 842, 177)
  f.rail("kv", "key", 131)

  f.put("mask", 663, 177, 37)
  f.put("channel", 485, 177, 53)
  f.put("dot", 201, 313, 62)
  f.put("sqrt", 392, 313, 76)
  f.put("gate", 583, 313, 63)
  f.rail("x", "dot", 265)
  f.rail("key", "dot", 265)
  f.rail("mask", "gate", 265)
  f.rail("channel", "dot", 278)
  f.inlet("channel", "dot", 45)
  f.put("offset", 583, 446)
  f.via("mask", "offset", [715, 177], [715, 446])
  f.put("update", 392, 446, 73)
  f.via("x", "update", [100, 446])
  if (f.has("offset")) {
    f.height += 44
    f.via("value", "update", [842, 537], [392, 537])
  } else f.via("value", "update", [842, 446])
  f.rail("gate", "update", 399)
  f.inlet("gate", "update", 46)
  f.inlet("x", "dot", -20)
  f.inlet("key", "dot", 20)
  return f
}

function experts(ops: Op[]) {
  const moe = ops.some((op) => op.id === "dispatch")
  const shared = ops.some((op) => op.id === "shared")
  const latent = ops.some((o) => o.id === "latent-in")
  const f = new Flow(ops, moe ? 1240 : 888, latent ? 767 : moe ? (shared ? 630 : 486) : 273)
  const row = moe ? 250 : 47
  const x = moe ? 455 : 277
  f.put("norm", 90, latent ? 394 : row)
  f.put("latent-in", 90, row)
  f.put("gate", x, row, 58)
  f.put("up", x, row + 144, 58)
  f.put("activation", x + 179, row, 55)
  f.put("mul", x + 352, row, 20)
  f.put("down", moe ? x + 515 : 792, row, 54)
  f.put("dispatch", 270, row, 44)
  f.trunk(moe ? "dispatch" : "norm", "up", x - 93)
  f.via("up", "mul", [x + 352, row + 144])
  if (!moe && f.has("post-norm")) {
    f.height = 315
    f.put("post-norm", 792, 207)
  }
  if (!moe) return f
  // Route indices into dispatch; the weight line remains above the expert group.
  const hash = f.has("table")
  f.put("router", 90, 78)
  if (latent) f.trunk("norm", "router", 8)
  f.put("token", 270, 78, 32)
  f.put("table", 455, 78)
  f.put("top", 270, 78, 50)
  f.put("weights", 1150, 78, 59)
  f.rail("router", "weights", 14)
  if (hash) f.rail("table", "dispatch", 164)
  f.put("aggregate", 1150, row, 62)
  const bottom = latent ? 685 : 548
  f.put("latent-norm", 1150, 395)
  f.put("latent-out", 1150, f.has("latent-norm") ? 540 : 412)
  if (f.has("post-norm")) {
    f.put("post-norm", 930, bottom, 70)
    f.put("sum", 1150, 540, 20)
    f.via("shared", "sum", [455, 540])
    f.via("sum", "post-norm", [1150, bottom])
  } else f.put("sum", 1150, bottom, 20)
  f.put("shared", 455, bottom, 68)
  f.via("norm", "shared", [90, bottom])
  return f
}

function taps(ops: Op[]) {
  const sources = ops.filter((o) => o.id.startsWith("tap"))
  const middle = 45 + 68 * (sources.length - 1)
  const f = new Flow(ops, 870, middle * 2 + 34)
  sources.forEach((op, i) => {
    const id = "mean" + op.id.slice(3)
    f.put(op.id, 92, 45 + 136 * i)
    f.put(id, 269, 45 + 136 * i, 58)
  })
  f.put("cat", 454, middle, 35)
  f.put("proj", 615, middle, 58)
  f.put("main", 778, middle, 60)
  sources.forEach((op, i) => {
    if (i * 2 !== sources.length - 1) {
      const from = "mean" + op.id.slice(3)
      f.trunk(from, "cat", 373)
      f.inlet(from, "cat", i === 0 ? -17 : 17)
    }
  })
  return f
}
function head(ops: Op[]) {
  const f = new Flow(ops, 893, 426)
  f.put("x", 93, 48)
  f.put("collapse", 269, 48, 63)
  f.put("norm", 444, 48, 63)
  f.put("logits", 619, 48, 57)
  f.put("prev", 93, 199, 40)
  f.put("markov", 269, 199)
  f.put("bias", 444, 199, 55)
  f.put("sum", 619, 199, 20)
  f.put("sample", 799, 199, 62)
  f.put("concat", 444, 350)
  f.put("confidence", 619, 350, 57)
  f.put("accept", 799, 350, 44)
  f.via("collapse", "concat", [362, 48], [362, 350])
  f.via("markov", "concat", [269, 350])
  f.inlet("collapse", "concat", -11)
  f.inlet("markov", "concat", 11)
  return f
}
function flashLayout(ops: Op[]) {
  const full = ops.some((o) => o.id === "index-score")
  const f = new Flow(ops, 1132, full ? 717 : 548)
  const row = (y: number, ids: string[]) =>
    ids.forEach((id, i) => f.put(id, [94, 280, 466, 652, 838, 1040][i], y, 53))
  row(46, ["norm", "latent", "qnorm", "qproj", "q", "attn-score"])
  f.put("qnorm", 466, 46, 66)
  f.put("norm", 94, 46, 37)
  if (!full) {
    ;["kvproj", "kvnorm", "kv-rope", "kv", "visible", "sink", "softmax"].forEach((id, i) =>
      f.put(id, 80 + 160 * i, 196, id === "kvnorm" ? 66 : 48),
    )
    row(337, ["", "cache", "topk", "context", "", "reduce"])
    row(474, ["", "", "", "out", "wo-a", "inverse"])
    f.put("softmax", 1040, 196, 53)
    f.put("norm", 80, 46, 37)
    f.put("context", 720, 337)
    f.via("visible", "attn-score", [804, 196], [804, 139], [944, 139], [944, 46])
    f.via("kv", "attn-score", [804, 196], [804, 139], [944, 139], [944, 46])
    f.inlet("visible", "attn-score", 17)
    f.inlet("kv", "attn-score", 17)
    f.via("visible", "reduce", [804, 196], [804, 337])
    f.via("kv", "reduce", [804, 196], [804, 337])
    f.rail("cache", "visible", 279)
    f.rail("topk", "visible", 298)
    f.inlet("topk", "visible", -22)
    f.inlet("cache", "visible", 21)
    return f
  }
  row(196, ["", "index-weights", "index-q", "index-score", "topk", "softmax"])
  row(346, ["compress", "wk", "index-key", "blocks", "sink", "reduce"])
  f.put("candidates", 280, 346)
  row(496, ["kvproj", "kvnorm", "kv-rope", "kv", "visible", "inverse"])
  f.put("cache", 94, 641)
  f.put("kvnorm", 280, 496, 66)
  f.put("wo-a", 1040, 641, 53)
  f.put("out", 838, 641, 53)
  f.trunk("norm", "index-weights", 188)
  f.trunk("norm", "kvproj", 8)
  f.via("compress", "cache", [94, 431], [181, 431], [181, 641])
  f.rail("index-weights", "index-score", 132)
  f.rail("candidates", "index-score", 288)
  f.inlet("candidates", "index-score", -24)
  f.trunk("index-key", "index-score", 566)
  f.inlet("index-key", "index-score", 18)
  f.rail("cache", "visible", 584)
  f.trunk("topk", "visible", 922)
  f.inlet("topk", "visible", -16)
  f.trunk("visible", "attn-score", 953)
  f.trunk("visible", "reduce", 953)
  f.inlet("visible", "reduce", 15)
  f.inlet("visible", "attn-score", 17)
  f.trunk("sink", "softmax", 938)
  f.inlet("sink", "softmax", 18)
  return f
}

function attention(ops: Op[]) {
  const has = (id: string) => ops.some((o) => o.id === id)
  if (!has("attn-score")) {
    if (has("delta")) return recurrent(ops)
    if (has("kv-rope")) {
      const f = new Flow(ops, 930, 146)
      ;["main", "kvproj", "kvnorm", "kv-rope", "cache"].forEach((id, i) =>
        f.put(id, 93 + 186 * i, 55, id === "kvnorm" ? 66 : 48),
      )
      return f
    }
    const f = new Flow(ops, 590, 146)
    f.put("main", 92, 55)
    f.put("kv", 295, 55, 69)
    f.put("cache", 497, 55)
    return f
  }
  if (has("sink")) return flashLayout(ops)
  if (has("Qproj")) return grouped(ops)
  if (!has("cache") && !has("topk") && !has("q-nope")) return windowed(ops)
  const f = new Flow(ops, has("pass-input") ? 952 : 888, 553)
  // Query across the top, independent window below, optional index in between.
  f.put("norm", 101, 46, 41)
  f.put("latent", 292, 46, 57)
  f.put("q", 492, 46, 53)
  f.put("q-nope", 492, 46, 53)
  f.inlet("q-nope", "attn-score", -18)
  f.put("attn-score", 776, 46, 51)
  f.put("softmax", 776, 188, 53)
  f.put("reduce", 776, 331, 67)
  if (has("q-nope")) {
    f.height = 695
    f.put("gate", 101, 615)
    f.trunk("norm", "gate", 6)
    f.put("output-gate", 776, 475)
    f.via("gate", "output-gate", [690, 615], [690, 475])
    f.put("out", 776, 615, 58)
  } else if (has("wo-a")) {
    f.put("wo-a", 776, 475, 53)
    f.put("out", 776, 610, 53)
    f.height = 688
  } else f.put("out", 776, 475, 58)
  if (has("pass-input")) {
    f.height = 974
    f.put("saved", 492, 475)
    f.put("pass-input", 101, 758)
    f.put("pass-window", 292, 617)
    f.via("pass-input", "pass-window", [101, 617])
    f.put("banks", 492, 617)
    f.put("pass-q", 292, 758)
    f.put("pass-score", 492, 758)
    f.put("joint", 492, 895)
    f.put("pass-values", 676, 895)
    f.via("banks", "pass-values", [676, 617])
    f.put("pass-out", 858, 895)
  }
  f.put("kv", 101, 475, 50)
  f.trunk("norm", "kv", 16)
  f.put("compress", 101, 188, 65)
  f.put("cache", 101, 331, 47)
  f.put("index-key", has("index-norm") ? 101 : 292, 188, 48)
  f.put("index-norm", 292, 188, 49)
  f.put("index-score", 492, 188, 45)
  f.put("topk", 492, 331, 54)
  f.rail("latent", "index-score", 137)
  if (!has("index-norm") && ops.find((op) => op.id === "index-key")?.inputs.x?.node === "norm") {
    f.trunk("norm", "index-key", 194)
  }
  f.trunk("topk", "attn-score", 602)
  const route: Point[] = has("saved")
    ? [
        [101, 563],
        [661, 563],
      ]
    : [[661, 475]]
  f.via("kv", "attn-score", ...route, [661, 46])
  f.via("kv", "reduce", ...route, [661, 331])
  f.via("cache", "attn-score", [101, 421], [632, 421], [632, 46])
  f.via("cache", "reduce", [101, 421], [632, 421], [632, 331])
  f.inlet("latent", "index-score", 16)
  f.inlet("cache", "reduce", -12)
  f.inlet("kv", "reduce", 12)
  f.inlet("q", "attn-score", -18)
  f.inlet("topk", "attn-score", -6)
  f.inlet("cache", "attn-score", 6)
  f.inlet("kv", "attn-score", 18)
  return f
}
function windowed(ops: Op[]) {
  const f = new Flow(ops, 789, 397)
  f.put("norm", 96, 47)
  f.put("latent", 292, 47, 57)
  f.put("q", 491, 47, 57)
  f.put("attn-score", 686, 47, 55)
  f.put("main", 96, 183)
  f.put("kv", 292, 183, 52)
  f.trunk("norm", "kv", 194)
  f.inlet("norm", "kv", -10)
  f.inlet("main", "kv", 10)
  f.inlet("kv", "attn-score", 12)
  f.via("kv", "attn-score", [585, 183], [585, 47])
  f.put("softmax", 686, 183, 54)
  if (f.has("wo-a")) {
    f.put("reduce", 686, 320, 64)
    f.put("wo-a", 490, 320, 53)
    f.put("out", 292, 320, 53)
    f.rail("kv", "reduce", 268)
    f.inlet("kv", "reduce", -20)
  } else {
    f.put("reduce", 490, 320, 64)
    f.put("out", 686, 320, 58)
    f.via("kv", "reduce", [292, 320])
    f.rail("softmax", "reduce", 273)
  }
  return f
}
function grouped(ops: Op[]) {
  const gated = ops.some((o) => o.id === "gate")
  const sparse = ops.some((o) => o.id === "visible")
  const dy = sparse ? 266 : 0
  const f = new Flow(ops, 921, dy + (gated ? 532 : 406))
  f.put("norm", 92, dy + 180, 37)
  for (const [i, name] of ["Q", "K"].entries()) {
    const y = dy + 45 + 135 * i
    f.put(name + "proj", 259, y, 58)
    f.put(name + "norm", 430, y, 59)
    f.put(i ? "kv" : "q", 612, y, 51)
  }
  f.trunk("norm", "Qproj", 169)
  f.put("v", 259, dy + 315, 57)
  f.trunk("norm", "v", 169)
  f.put("attn-score", 815, dy + 45, 52)
  f.trunk("kv", "attn-score", 711)
  f.inlet("kv", "attn-score", 13)
  f.put("softmax", 815, dy + 180, 49)
  f.put("reduce", 612, dy + 315, 64)
  f.rail("softmax", "reduce", dy + 269)
  f.put("gate", 259, dy + 451, 58)
  f.via("norm", "gate", [92, dy + 451])
  f.put("output-gate", 612, dy + 451, 65)
  f.put("out", 815, dy + (gated ? 451 : 315), 56)
  if (sparse) {
    f.put("index-q", 259, 45)
    f.put("index-key", 259, 175)
    f.put("index-score", 430, 110)
    f.put("topk", 612, 110)
    f.put("visible", 815, 110)
    for (const [i, id] of ["index-q", "index-key"].entries()) {
      f.via("norm", id, [92, i ? 175 : 45])
      f.trunk(id, "index-score", 345)
      f.inlet(id, "index-score", i ? 10 : -10)
    }
  }
  return f
}
function recurrent(ops: Op[]) {
  const f = new Flow(ops, 866, 406)
  f.put("norm", 93, 45)
  f.put("proj", 273, 45, 54)
  f.put("conv", 463, 45, 65)
  f.put("state", 762, 45)
  f.put("gates", 273, 180)
  f.put("delta", 463, 180, 64)
  f.via("state", "delta", [762, 180])
  f.trunk("norm", "gates", 180)
  f.put("z", 273, 316, 58)
  f.via("norm", "z", [93, 316])
  f.put("gate", 463, 316, 68)
  f.put("out", 762, 316, 58)
  return f
}

function gatedResidual(ops: Op[]) {
  const f = new Flow(ops, 910, 268)
  f.put("x", 92, 47)
  f.put("branch-norm", 268, 47)
  f.put("hc-down", 445, 47)
  f.put("hc-up", 621, 47)
  f.put("reduce", 808, 47)
  f.rail("branch-norm", "reduce", 180)
  f.put("weight", 445, 47)
  f.put("block", 445, 160)
  f.put("post", 621, 47)
  f.via("block", "post", [621, 160])
  f.put("sum", 808, 47, 67)
  f.rail("x", "sum", 249)
  return f
}

function embeddingInjection(ops: Op[]) {
  const f = new Flow(ops, 958, 442)
  f.put("hash", 96, 200)
  f.put("table", 286, 200)
  f.put("ple-key", 481, 200)
  f.put("ple-value", 481, 351)
  f.trunk("table", "ple-value", 379)
  f.put("x", 286, 47)
  f.put("gate", 671, 200)
  f.via("x", "gate", [671, 47])
  f.put("gated-value", 671, 351)
  f.put("ple-norm", 857, 351)
  f.put("ple-conv", 857, 200)
  f.put("update", 857, 47)
  f.via("gated-value", "update", [765, 351], [765, 47])
  f.inlet("gated-value", "update", 13)
  return f
}
function gatedMLA(ops: Op[]) {
  const pooled = ops.some((o) => o.id === "pool")
  const f = new Flow(ops, pooled ? 1280 : 1100, 578)
  const x = pooled ? 1186 : 1006
  f.put("norm", 90, 48)
  f.put("latent", 280, 48)
  f.put("q", 470, 48)
  f.put("attn-score", x - 190, 48)
  f.put("sink", x, 48)
  f.put("softmax", x, 191, 65)

  f.put("reduce", x, 341)
  f.put("gate", 280, 488)

  f.put("output-gate", x - 375, 488)
  f.put("out", x - 190, 488)
  f.put("post-norm", x, 488, 70)
  f.via("reduce", "output-gate", [x, 451], [x - 375, 451])
  f.put("kv", x - 190, 341)
  f.put("index-key", 280, 191)
  f.put("pool", 470, 191, 73)
  f.put("index-score", x - 540, 191)
  f.put("index-weights", 280, 341)
  f.put("topk", x - 365, 191)
  f.put("expand", x - 190, 191)
  f.put("window", x - 365, 191)
  f.via("norm", "index-weights", [90, 341])
  f.via("index-weights", "index-score", [x - 540, 341])
  f.via("norm", "kv", [90, 435], [x - 190, 435])
  f.via("norm", "gate", [90, 488])
  f.via("norm", "index-key", [90, 191])
  f.rail("latent", "index-score", 149)
  if (pooled) {
    f.via("kv", "attn-score", [x - 277, 341], [x - 277, 132], [x - 190, 132])
    f.inlet("kv", "attn-score", -30)
  }

  f.via("attn-score", "softmax", [x - 98, 48], [x - 98, 191])
  if (!pooled) {
    f.rail("window", "attn-score", 133)
    f.rail("topk", "attn-score", 133)
    f.inlet("topk", "attn-score", -30)
    f.inlet("window", "attn-score", -30)
  }

  return f.finish()
}

export function paperLayout(ops: Op[], step: Step) {
  if (ops.some((o) => o.id === "ihc-pre")) {
    const f = new Flow(ops, 840, 334)
    f.put("x", 100, 46)
    f.put("coeff", 306, 46, 77)
    f.put("ihc-pre", 515, 46)
    f.put("weight", 306, 220)
    f.put("collapse", 515, 220, 72)
    f.put("norm", 735, 220, 70)
    f.via("x", "collapse", [100, 146], [407, 146], [407, 220])
    return f.finish()
  }
  if (ops.some((o) => o.id === "ihc-post")) {
    const f = new Flow(ops, 644, 308)
    f.put("x", 540, 45)
    f.put("ihc-post", 306, 45)
    f.put("block", 95, 215)
    f.put("post", 306, 215)
    f.put("sum", 540, 215, 68)
    return f.finish()
  }
  if (ops.some((o) => o.id === "sink") && ops.some((o) => o.id === "output-gate")) return gatedMLA(ops)

  if (ops.some((o) => o.id === "store")) {
    const f = new Flow(ops, 570, 244)
    f.put("x", 100, 48)
    f.put("block", 100, 168)
    f.put("store", 460, 48)
    f.put("start", 460, 168)
    return f.finish()
  }
  if (ops.some((o) => o.id === "attnres")) {
    const f = new Flow(ops, 802, 390)
    f.put("x", 100, 48)
    f.put("stored-blocks", 100, 186)
    f.put("bank", 300, 48)
    f.via("stored-blocks", "bank", [201, 186], [201, 48])
    f.inlet("stored-blocks", "bank", 12)
    f.put("depth", 500, 48)
    f.put("softmax", 700, 48)
    f.put("attnres", 500, 186)
    f.via("bank", "attnres", [300, 186])
    f.via("softmax", "attnres", [700, 186])
    f.put("norm", 500, 315)
    return f.finish()
  }
  if (ops.some((o) => o.id === "branch-norm")) return gatedResidual(ops).finish()
  if (ops.some((o) => o.id === "ple-key")) return embeddingInjection(ops).finish()
  switch (step.id) {
    case "inject":
    case "write":
      return write(ops).finish()
    case "memory":
      return memory(ops).finish()
    case "ffn":
      return experts(ops).finish()
    case "taps":
      return taps(ops).finish()
    case "head":
      return head(ops).finish()
    case "attn":
      return attention(ops).finish()
  }
}
