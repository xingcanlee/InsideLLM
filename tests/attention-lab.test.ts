import temml from "temml"
import { describe, expect, it } from "vitest"
import { models } from "../src/domain/catalog"
import { graphFor } from "../src/domain/graph"
import { stepsFor } from "../src/domain/steps"
import { buildArchSpec, spineArchForScene } from "../src/ui/attention-lab/flow/spec"
import { href, initial, parseRoute } from "../src/domain/navigation"
import { computeBudget, formatBytes, formatContext } from "../src/domain/attention-lab/budget"
import {
  computeBlocks,
  computeCausalLinearEquiv,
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
  TOKEN_WORDS,
  TOKENS,
  type Cell,
  type Mat,
} from "../src/domain/attention-lab/math"
import {
  buildLabHref,
  buildLesson,
  defaultLabState,
  defaultModelForScene,
  parseLabRoute,
  SCENES,
  sceneForLayer,
  stageIndexForOp,
  type SceneId,
} from "../src/domain/attention-lab/scenes"

const FORBIDDEN_UNICODE_MATH = /[×−ᵀᶜᴷⱽ√∞·≈]/

function assertValidTex(tex: string | undefined, label: string) {
  expect(tex, `${label} missing tex`).toBeTruthy()
  expect(FORBIDDEN_UNICODE_MATH.test(tex!), `${label} contains forbidden unicode math: ${tex}`).toBe(false)
  expect(temml.renderToString(tex!, { throwOnError: true })).toContain("<math")
}

function assertDerivedMat(mat: Mat, label: string) {
  const seen = new Set<string>()
  for (const row of mat) {
    for (const cell of row) {
      expect(seen.has(cell.id), `duplicate cell id ${cell.id} in ${label}`).toBe(false)
      seen.add(cell.id)
      expect(cell.src.length, `cell ${cell.id} in ${label} missing src`).toBeGreaterThan(0)
      assertValidTex(cell.tex, `${label}:${cell.id}`)
    }
  }
}

function entropy(probs: Cell[]): number {
  let h = 0
  for (const c of probs) {
    if (c.v > 1e-12) h -= c.v * Math.log(c.v)
  }
  return h
}

describe("attention-lab math engine", () => {
  it("formats numbers and LaTeX factors cleanly", () => {
    expect(fmtNum(-0)).toBe("0.00")
    expect(fmtNum(-Infinity)).toBe("-∞")
    expect(texNum(-Infinity)).toBe("-\\infty")
    expect(texFactor(-0.38)).toBe("(-0.38)")
    expect(texFactor(0.41)).toBe("0.41")
    expect(TOKEN_WORDS).toHaveLength(TOKENS.length)
    expect(TOKEN_WORDS).toEqual(["小猫", "坐", "在", "柔软", "垫子", "上"])
  })

  it("computes dense attention in prefill and decode with causal mask, scaling entropy, and valid provenance/LaTeX", () => {
    const prefillScaled = computeDense({
      query: 4,
      head: 0,
      decode: false,
      scaled: true,
      rope: true,
      qkNorm: "head",
      outputGate: true,
    })
    expect(prefillScaled.input).toHaveLength(6)
    expect(prefillScaled.input[0]).toHaveLength(8)
    expect(prefillScaled.q).toHaveLength(6)
    expect(prefillScaled.q[0]).toHaveLength(4)
    expect(prefillScaled.raw).toHaveLength(6)
    expect(prefillScaled.raw[0]).toHaveLength(6)
    expect(prefillScaled.y).toHaveLength(6)
    expect(prefillScaled.y[0]).toHaveLength(8)

    // Strict causal mask: j > i is masked (-Infinity in raw/score, 0 in prob)
    for (let i = 0; i < 6; i++) {
      let rowSum = 0
      for (let j = 0; j < 6; j++) {
        if (j > i) {
          expect(prefillScaled.raw[i][j].masked).toBe(true)
          expect(prefillScaled.raw[i][j].v).toBe(-Infinity)
          expect(prefillScaled.prob[i][j].v).toBe(0)
        } else {
          expect(prefillScaled.raw[i][j].masked).toBeFalsy()
          expect(Number.isFinite(prefillScaled.raw[i][j].v)).toBe(true)
          rowSum += prefillScaled.prob[i][j].v
        }
      }
      expect(rowSum).toBeCloseTo(1, 6)
    }

    const decodeScaled = computeDense({
      query: 4,
      head: 0,
      decode: true,
      scaled: true,
      rope: true,
    })
    expect(decodeScaled.input).toHaveLength(1)
    expect(decodeScaled.q).toHaveLength(1)
    expect(decodeScaled.k).toHaveLength(5)
    expect(decodeScaled.v).toHaveLength(5)
    expect(decodeScaled.prob).toHaveLength(1)
    expect(decodeScaled.prob[0]).toHaveLength(5)
    expect(decodeScaled.out).toHaveLength(1)
    expect(decodeScaled.y).toHaveLength(1)
    expect(decodeScaled.y[0]).toHaveLength(8)

    const decodeUnscaled = computeDense({
      query: 4,
      head: 0,
      decode: true,
      scaled: false,
      rope: true,
    })
    // Scaling softens softmax (higher entropy than unscaled)
    expect(entropy(decodeScaled.prob[0])).toBeGreaterThan(entropy(decodeUnscaled.prob[0]))
    expect(entropy(decodeScaled.prob[0])).toBeGreaterThan(entropy(decodeScaled.unscaledProb[0]))

    // Check provenance & Temml validity on every derived matrix
    assertDerivedMat(prefillScaled.q, "q")
    assertDerivedMat(prefillScaled.k, "k")
    assertDerivedMat(prefillScaled.raw, "raw")
    assertDerivedMat(prefillScaled.score, "score")
    assertDerivedMat(prefillScaled.prob, "prob")
    assertDerivedMat(prefillScaled.out, "out")
    assertDerivedMat(prefillScaled.gated, "gated")
    assertDerivedMat(prefillScaled.y, "y")

    // KV sharing (kvGroups = 1) shares K/V across both heads while Q/out stay distinct
    const mqa = computeDense({
      query: 4,
      head: 0,
      decode: true,
      scaled: true,
      rope: true,
      kvGroups: 1,
    })
    expect(mqa.heads[0].k[0][0].v).toBeCloseTo(mqa.heads[1].k[0][0].v, 10)
    expect(mqa.heads[0].out[0][0].v).not.toBeCloseTo(mqa.heads[1].out[0][0].v, 3)
  })

  it("computes Online Softmax matching exact full-row Softmax x V within 1e-6", () => {
    const dense = computeDense({ query: 5, head: 0, decode: false, scaled: true, rope: true })
    for (const rowIdx of [0, 3, 5]) {
      for (const blockSize of [1, 2, 3]) {
        const steps = computeOnlineSoftmax(dense.score[rowIdx], dense.v, blockSize)
        const last = steps[steps.length - 1]
        for (let c = 0; c < dense.out[rowIdx].length; c++) {
          expect(Math.abs(last.out[c].v - dense.out[rowIdx][c].v)).toBeLessThan(1e-6)
        }
        assertDerivedMat([last.acc], `osm-acc-${rowIdx}-${blockSize}`)
        assertDerivedMat([last.out], `osm-out-${rowIdx}-${blockSize}`)
      }
    }
  })

  it("preserves RoPE relative position invariance across all frequencies", () => {
    for (let freqIdx = 0; freqIdx < 4; freqIdx++) {
      for (let m = 0; m < 6; m++) {
        for (let n = 0; n < 6; n++) {
          const a = computeRoPE({ queryPos: m, keyPos: n, freqIdx })
          const b = computeRoPE({ queryPos: m + 1, keyPos: n + 1, freqIdx })
          expect(Math.abs(a.dotProduct - b.dotProduct)).toBeLessThan(1e-12)
          expect(b.relTheta).toBeCloseTo(a.relTheta, 12)
        }
      }
    }
  })

  it("proves MLA weight absorption equivalence and coupled RoPE counterexample", () => {
    for (const decode of [true, false]) {
      for (const noPE of [false, true]) {
        const mla = computeMLA({ query: 4, decode, absorb: true, noPE, coupledRope: false })
        expect(mla.maxAbsorbDiff).toBeLessThan(1e-6)
        assertDerivedMat(mla.qAbsorbed, "mla-qAbsorbed")
        assertDerivedMat(mla.outAbsorb, "mla-outAbsorb")
        assertDerivedMat(mla.outExpand, "mla-outExpand")
      }
    }

    const decoupled = computeMLA({ query: 4, decode: true, absorb: false, noPE: false, coupledRope: false })
    const coupled = computeMLA({ query: 4, decode: true, absorb: false, noPE: false, coupledRope: true })
    let maxContentDiff = 0
    for (let c = 0; c < decoupled.content[0].length; c++) {
      maxContentDiff = Math.max(maxContentDiff, Math.abs(decoupled.content[0][c].v - coupled.content[0][c].v))
    }
    expect(maxContentDiff).toBeGreaterThan(1e-3)
    expect(coupled.maxAbsorbDiff).toBeGreaterThan(1e-3)
  })

  it("proves linear attention associativity and distinguishes GDN scalar vs KDA per-channel decay", () => {
    for (let q = 0; q < 6; q++) {
      const equiv = computeCausalLinearEquiv(q)
      expect(equiv.maxDiff).toBeLessThan(1e-6)
      assertDerivedMat(equiv.lhsOut, `equiv-lhs-${q}`)
      assertDerivedMat(equiv.rhsOut, `equiv-rhs-${q}`)
    }

    const gdn = computeDelta({ channelDecay: false })
    const kda = computeDelta({ channelDecay: true })
    expect(gdn).toHaveLength(6)
    expect(kda).toHaveLength(6)

    for (let t = 0; t < 6; t++) {
      const gdnDecays = gdn[t].decay.map((r) => r[0].v)
      expect(new Set(gdnDecays).size).toBe(1)
      expect(gdnDecays[0]).toBeGreaterThan(0.35)
      expect(gdnDecays[0]).toBeLessThan(0.92)

      const kdaDecays = kda[t].decay.map((r) => r[0].v)
      expect(new Set(kdaDecays).size).toBe(4)
      for (const a of kdaDecays) {
        expect(a).toBeGreaterThan(0.25)
        expect(a).toBeLessThan(0.95)
      }

      assertDerivedMat(kda[t].faded, `kda-faded-${t}`)
      assertDerivedMat(kda[t].err, `kda-err-${t}`)
      assertDerivedMat(kda[t].update, `kda-update-${t}`)
      assertDerivedMat(kda[t].state, `kda-state-${t}`)
      assertDerivedMat(kda[t].out, `kda-out-${t}`)
    }
  })

  it("computes non-negative DSA indexer scores, per-head differentiation, and loop joint softmax", () => {
    const dsa = computeDSA({
      query: 5,
      layerIdx: 26,
      noPE: false,
      reuseSource: null,
      inLoop: true,
      indexPool: false,
      gatedMLA: true,
    })
    for (const w of dsa.headWeights[0]) expect(w.v).toBeGreaterThan(0.15)
    for (const s of dsa.scores[0]) expect(s.v).toBeGreaterThanOrEqual(0)
    expect(dsa.scores[0].some((s) => s.v > 0)).toBe(true)
    expect(dsa.topIds).toHaveLength(2)

    // Same shared Top-2 indices produce genuinely different attention weights across heads
    const p0 = dsa.heads[0].prob[0].map((c) => c.v)
    const p1 = dsa.heads[1].prob[0].map((c) => c.v)
    expect(Math.abs(p0[0] - p1[0])).toBeGreaterThan(0.02)

    // Loop joint softmax sums to 1
    expect(dsa.loopLocalKV).not.toBeNull()
    expect(dsa.loopJointProb).not.toBeNull()
    const sumJoint = dsa.loopJointProb![0][0].reduce((a, c) => a + c.v, 0)
    expect(sumJoint).toBeCloseTo(1, 6)
    assertDerivedMat(dsa.scores, "dsa-scores")
    assertDerivedMat(dsa.heads[0].out, "dsa-h0-out")
  })

  it("computes non-negative MSA / QSA block scores and expanded causal attention", () => {
    for (const mode of ["msa", "qsa"] as const) {
      const res = computeBlocks({ query: 4, mode, outputGate: mode === "qsa" })
      for (const s of res.blockScores[0]) expect(s.v).toBeGreaterThanOrEqual(0)
      expect(res.expandedIds.length).toBeGreaterThan(0)
      expect(res.expandedIds.every((id) => id <= 4)).toBe(true)
      assertDerivedMat(res.heads[0].prob, `blocks-${mode}-prob`)
    }
  })

  it("computes CSA / HCA compression, gated vs mean pooling, joint sink softmax, and inverse RoPE", () => {
    const csaGated = computeCompression({
      mode: "csa",
      meanPool: false,
      query: 4,
      sinkBias: 0.5,
      layerIdx: 2,
    })
    const csaMean = computeCompression({ mode: "csa", meanPool: true, query: 4, sinkBias: 2.0, layerIdx: 2 })
    const hca = computeCompression({ mode: "hca", meanPool: false, query: 4, sinkBias: 0.5, layerIdx: 3 })

    // CSA overlapping preceding group: C0 uses 0..3, C1 uses 0..7
    expect(csaGated.slots[0].allRange).toEqual([0, 3])
    expect(csaGated.slots[1].allRange).toEqual([0, 7])
    expect(csaGated.indexProj.topSlots).toHaveLength(2)

    // HCA stride 128, all slots visible without indexer
    expect(hca.stride).toBe(128)
    expect(hca.indexProj.topSlots).toEqual([0, 1, 2, 3])

    // Gated vs mean pool differs
    expect(csaGated.pooling.pooled[0][0].v).not.toBeCloseTo(csaMean.pooling.pooled[0][0].v, 2)

    // Joint Softmax sums to 1 and higher sinkBias absorbs more mass
    expect(csaGated.joint.totalMass).toBeCloseTo(1, 6)
    expect(csaMean.joint.sinkProb.v).toBeGreaterThan(csaGated.joint.sinkProb.v)

    // Inverse RoPE keeps non-rotated dims 2 & 3 unchanged
    expect(csaGated.inverseRope.out[0][2].v).toBeCloseTo(csaGated.inverseRope.y[0][2].v, 10)
    expect(csaGated.inverseRope.out[0][3].v).toBeCloseTo(csaGated.inverseRope.y[0][3].v, 10)
    assertDerivedMat(csaGated.inverseRope.out, "csa-inv-rope")
  })

  it("computes SWA ring buffer eviction and joint window + sink softmax", () => {
    const swa = computeSWA({ query: 140, contextLen: 256, windowSize: 128, sinkBias: 0.5 })
    expect(swa.start).toBe(13)
    expect(swa.end).toBe(140)
    expect(swa.visibleCount).toBe(128)
    expect(swa.ringSlot).toBe(140 % 128)
    expect(swa.overwritten).toBe(12)
    expect(swa.joint.totalMass).toBeCloseTo(1, 6)
  })

  it("computes CSA2 candidate pool neighbor recovery and reuse-layer Q differentiation", () => {
    const csa2 = computeCSA2({
      query: 4,
      ratio: 1,
      ownerLayer: 20,
      reindexLayer: 24,
      currentLayer: 26,
      sinkBias: 0.5,
    })

    for (const s of csa2.ownerScores[0]) expect(s.v).toBeGreaterThanOrEqual(0)
    for (const s of csa2.reindexScores[0]) expect(s.v).toBeGreaterThanOrEqual(0)
    expect(csa2.candidatePool).toHaveLength(4)

    // Key pedagogical guarantee: a position NOT in L_owner's Top-2 enters candidatePool via its block neighbor
    // and gets picked in L_reindex's Top-2!
    const recovered = csa2.reindexTop2.filter((p) => !csa2.ownerTop2.includes(p))
    expect(recovered.length).toBeGreaterThanOrEqual(1)
    for (const p of csa2.reindexTop2) expect(csa2.candidatePool).toContain(p)

    // L_reuse inherits the exact same Top-2 as L_reindex, yet computes different main attention weights!
    expect(csa2.reuseTop2).toEqual(csa2.reindexTop2)
    expect(Math.abs(csa2.reuseMainProb[0][0].v - csa2.reindexMainProb[0][0].v)).toBeGreaterThan(0.05)

    // Joint softmax sums to 1 & Inverse RoPE preserves dims 2..3
    expect(csa2.joint.totalMass).toBeCloseTo(1, 6)
    expect(csa2.inverseRope.out[0][2].v).toBeCloseTo(csa2.inverseRope.y[0][2].v, 10)
    assertDerivedMat(csa2.ownerScores, "csa2-ownerScores")
    assertDerivedMat(csa2.blockMax, "csa2-blockMax")
  })
})

describe("attention-lab scenes, catalog coverage, and budgets", () => {
  it("maps every layer across all 47 catalog models to valid scenes, lessons, Temml formulas, and budgets", () => {
    expect(models.length).toBe(47)
    const testedFormulas = new Set<string>()

    for (const scene of SCENES) {
      const def = defaultModelForScene(models, scene.id)
      const lesson = buildLesson(def.m, def.l, scene.id)
      expect(lesson.steps.length).toBeGreaterThanOrEqual(3)
      for (const s of lesson.steps) {
        testedFormulas.add(s.formula)
        expect(s.summary, `${scene.id}:${s.id} renders as plain text`).not.toMatch(/\\[a-zA-Z]+|_\{/)
        expect(s.plainHint.trim().length, `${scene.id}:${s.id} missing plainHint`).toBeGreaterThan(8)
      }
      const b = computeBudget(lesson, 8192)
      expect(b.storageBytes).toBeGreaterThan(0)
      expect(Number.isFinite(b.savingRatio)).toBe(true)
    }

    // Dense scene has 6 steps with beginner intuition at index 0
    const denseDef = defaultModelForScene(models, "dense")
    const denseLesson = buildLesson(denseDef.m, denseDef.l, "dense")
    expect(denseLesson.steps).toHaveLength(6)
    expect(denseLesson.steps.map((s) => s.id)).toEqual([
      "intuition",
      "qkv",
      "score",
      "softmax",
      "weighted",
      "online",
    ])

    for (const m of models) {
      for (const l of m.layers) {
        const scene = sceneForLayer(l)
        const lesson = buildLesson(m, l, scene)
        expect(lesson.steps.length).toBeGreaterThan(0)
        for (const s of lesson.steps) {
          testedFormulas.add(s.formula)
          expect(s.plainHint.trim().length, `${m.id}:L${l.index}:${s.id} missing plainHint`).toBeGreaterThan(
            8,
          )
        }

        for (const ctxLen of [512, 8192, 131072]) {
          const budget = computeBudget(lesson, ctxLen)
          expect(budget.storageBytes).toBeGreaterThan(0)
          expect(budget.baselineBytes).toBeGreaterThan(0)
          expect(Number.isFinite(budget.savingRatio)).toBe(true)
          expect(budget.mainReadUpperBound).toBeGreaterThanOrEqual(1)
        }
      }
    }

    for (const tex of testedFormulas) {
      assertValidTex(tex, "lesson-formula")
    }
  })

  it("maps operator IDs to meaningful stage indices and formats budgets cleanly", () => {
    const dsv41 = models.find((m) => m.id === "dsv41")!
    const lesson = buildLesson(dsv41, dsv41.layers[24], "csa2")
    expect(stageIndexForOp(lesson, "candidates")).toBe(1)
    expect(stageIndexForOp(lesson, "inverse")).toBe(4)
    expect(stageIndexForOp(lesson, "nonexistent")).toBe(0)

    expect(formatBytes(512)).toBe("512 B")
    expect(formatBytes(1024 * 16)).toBe("16.0 KB")
    expect(formatBytes(1024 * 1024 * 128)).toBe("128 MB")
    expect(formatContext(4096)).toBe("4K")
    expect(formatContext(1048576)).toBe("1M")
  })
})

describe("attention-lab routing", () => {
  it("distinguishes the complete diagram from the first step and preserves every flow index", () => {
    for (const scene of SCENES) {
      const { m, l } = defaultModelForScene(models, scene.id)
      const spec = buildArchSpec(spineArchForScene(scene.id), m, l, false, "decode")
      const base = "#/lab/" + scene.id
      expect(parseRoute(models, base).lab?.stage).toBeNull()
      expect(parseRoute(models, base + "?stage=bogus").lab?.stage).toBeNull()
      for (const stage of spec.steps.keys()) {
        const route = parseRoute(models, base + "?stage=" + stage)
        expect(route.lab?.stage).toBe(stage)
        expect(href(route)).toContain("stage=" + stage)
      }
    }
  })

  it("keeps compatible layer bindings and opens conflicting scene links in free mode", () => {
    const link = "#/lab/dsv4/layer/6?scene="
    const bound = parseRoute(models, link + "compression")
    expect(bound.lab?.free).toBe(false)
    expect(bound.layer).toBe(6)
    const unbound = parseRoute(models, link + "heads&stage=2")
    expect(unbound.lab?.free).toBe(true)
    expect(href(unbound)).toBe("#/lab/heads?stage=2")
    expect(parseRoute(models, href(unbound))).toEqual(unbound)
  })

  it("links each CSA flow step to an existing operator and back to the same step", () => {
    const m = models.find((entry) => entry.id === "dsv4")!
    const l = m.layers[6]
    const attn = stepsFor(m, l, "decode").find((step) => step.id === "attn")!
    const ops = graphFor(m, l, attn, "decode")
    const { steps } = buildArchSpec(spineArchForScene(sceneForLayer(l)), m, l, true, "decode")
    const targets = steps.map((step) => step.opIds.find((id) => ops.some((op) => op.id === id)))
    // V4's inverse rotation is part of Wo A, before the final Wo B projection.
    expect(targets).toEqual(["latent", "compress", "topk", "kv", "attn-score", "wo-a"])
    expect(steps[5].opIds).toContain("out")
    targets.forEach((id, index) => expect(steps.findIndex((step) => step.opIds.includes(id!))).toBe(index))
  })

  it("roundtrips free and bound lab routes through parseLabRoute/buildLabHref and parseRoute/href", () => {
    const prefillDefaultScenes = new Set<SceneId>(["dense", "rope", "heads", "delta"])

    // Free mode defaults & roundtrip across all 10 scenes
    for (const s of SCENES) {
      const def = defaultModelForScene(models, s.id)
      const baseLab = defaultLabState(s.id as SceneId, def.m, def.l, true)
      expect(baseLab.decode, `${s.id} free-mode default phase`).toBe(!prefillDefaultScenes.has(s.id))
      if (s.id === "dense") expect(baseLab.query).toBe(5)

      const cleanUrl = buildLabHref(baseLab, def.m.id, def.l.index)
      const cleanParsed = parseLabRoute(models, cleanUrl)
      expect(cleanParsed).not.toBeNull()
      expect(cleanParsed!.lab).toEqual(baseLab)

      // Toggle phase explicitly (both decode & prefill must roundtrip cleanly)
      for (const decode of [false, true]) {
        const lab = {
          ...baseLab,
          stage: Math.min(1, buildLesson(def.m, def.l, s.id).steps.length - 1),
          query: 3,
          decode,
        }
        const url = buildLabHref(lab, def.m.id, def.l.index)
        const parsed = parseLabRoute(models, url)
        expect(parsed).not.toBeNull()
        expect(parsed!.lab).toEqual(lab)

        const fullRoute = parseRoute(models, url)
        expect(fullRoute.view).toBe("lab")
        expect(fullRoute.lab).toEqual(lab)
        expect(parseRoute(models, href(fullRoute))).toEqual(fullRoute)
      }
    }

    // Bound mode: clean URL without scene param infers sceneForLayer
    const cleanBound = parseRoute(models, "#/lab/dsv41/layer/24")
    expect(cleanBound.view).toBe("lab")
    expect(cleanBound.model).toBe("dsv41")
    expect(cleanBound.layer).toBe(24)
    expect(cleanBound.lab?.free).toBe(false)
    expect(cleanBound.lab?.scene).toBe("csa2")
    expect(parseRoute(models, href(cleanBound))).toEqual(cleanBound)

    // Bound mode on KDA with channelDecay explicitly toggled OFF must roundtrip cleanly
    const kimi = models.find((m) => m.id === "kimi-k3")!
    const kdaRoute = parseRoute(models, "#/lab/kimi-k3/layer/0")
    expect(kdaRoute.lab?.channelDecay).toBe(true)
    kdaRoute.lab!.channelDecay = false
    kdaRoute.lab!.stage = 2
    const kdaUrl = href(kdaRoute)
    const kdaRestored = parseRoute(models, kdaUrl)
    expect(kdaRestored.lab?.channelDecay).toBe(false)
    expect(kdaRestored.lab?.stage).toBe(2)
    expect(kdaRestored.model).toBe(kimi.id)

    // Existing non-lab routes remain 100% backward compatible
    const dsv41 = models.find((m) => m.id === "dsv41")!
    const layerRoute = initial(dsv41, dsv41.layers[14], "decode", "attn")
    expect(layerRoute.lab).toBeNull()
    expect(parseRoute(models, href(layerRoute))).toEqual(layerRoute)
  })
})
