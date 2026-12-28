export type Cell = {
  id: string
  v: number
  src: string[]
  tex?: string
  masked?: boolean
}

export type Mat = Cell[][]

export const TOKENS = ["T0", "T1", "T2", "T3", "T4", "T5"] as const
export const TOKEN_WORDS = ["小猫", "坐", "在", "柔软", "垫子", "上"] as const
export const ROPE_FREQS = [0.75, 0.4, 0.18, 0.06] as const

export function fmtNum(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return v < 0 ? "-∞" : "∞"
  const n = Math.abs(v) < 1e-12 ? 0 : v
  return n.toFixed(digits)
}

export function texNum(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return v < 0 ? "-\\infty" : "\\infty"
  const n = Math.abs(v) < 1e-12 ? 0 : v
  return n.toFixed(digits)
}

export function texFactor(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return texNum(v, digits)
  const s = texNum(v, digits)
  return s.startsWith("-") ? `(${s})` : s
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v))
}

function rng(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return (s >>> 8) / 16777216
  }
}

function seededValues(seed: number, rows: number, cols: number, scale = 0.85): number[][] {
  const next = rng(seed)
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => {
      const raw = (next() * 2 - 1) * scale
      return Math.round(raw * 100) / 100
    }),
  )
}

function makeMat(prefix: string, values: number[][], rowOffset = 0): Mat {
  return values.map((row, r) =>
    row.map((v, c) => ({
      id: `${prefix}:${r + rowOffset}:${c}`,
      v,
      src: [],
    })),
  )
}

function uniqueSrc(ids: string[]): string[] {
  return [...new Set(ids)]
}

function dotRow(a: Cell[], b: Cell[], id: string, scale = 1, divisorTex?: string): Cell {
  let sum = 0
  const src: string[] = []
  const terms: string[] = []
  for (let k = 0; k < a.length; k++) {
    sum += a[k].v * b[k].v
    src.push(a[k].id, b[k].id)
    terms.push(`${texFactor(a[k].v)}\\times${texFactor(b[k].v)}`)
  }
  const v = sum * scale
  const expr = terms.join(" + ")
  const tex =
    scale === 1
      ? `${expr} = ${texNum(v)}`
      : divisorTex
        ? `\\frac{${expr}}{${divisorTex}} = ${texNum(v)}`
        : `(${expr})\\times${texFactor(scale)} = ${texNum(v)}`
  return { id, v, src: uniqueSrc(src), tex }
}

function matmul(
  A: Mat,
  B: Mat,
  prefix: string,
  opts: {
    transposeB?: boolean
    scale?: number
    divisorTex?: string
    causalMask?: (r: number, c: number) => boolean
    rowIds?: number[]
    colIds?: number[]
  } = {},
): Mat {
  const rows = A.length
  const cols = opts.transposeB ? B.length : (B[0]?.length ?? 0)
  const scale = opts.scale ?? 1
  return Array.from({ length: rows }, (_, r) => {
    const rId = opts.rowIds ? opts.rowIds[r] : r
    return Array.from({ length: cols }, (_, c) => {
      const cId = opts.colIds ? opts.colIds[c] : c
      const id = `${prefix}:${rId}:${cId}`
      const colVec = opts.transposeB ? B[c] : B.map((row) => row[c])
      if (opts.causalMask?.(r, c)) {
        return {
          id,
          v: -Infinity,
          src: uniqueSrc([...A[r].map((x) => x.id), ...colVec.map((x) => x.id)]),
          masked: true,
          tex: "-\\infty",
        }
      }
      return dotRow(A[r], colVec, id, scale, opts.divisorTex)
    })
  })
}

function scaleMat(A: Mat, factor: number, prefix: string, divisorTex?: string): Mat {
  return A.map((row, r) =>
    row.map((cell, c) => {
      const id = `${prefix}:${r}:${c}`
      if (cell.masked || !Number.isFinite(cell.v)) {
        return { id, v: -Infinity, src: [cell.id], masked: true, tex: "-\\infty" }
      }
      const v = cell.v * factor
      const tex =
        factor === 1
          ? `${texNum(cell.v)} = ${texNum(v)}`
          : divisorTex
            ? `\\frac{${texNum(cell.v)}}{${divisorTex}} = ${texNum(v)}`
            : `${texFactor(cell.v)}\\times${texFactor(factor)} = ${texNum(v)}`
      return { id, v, src: [cell.id], tex }
    }),
  )
}

function softmaxRow(
  row: Cell[],
  prefix: string,
  rowIdx: number,
  sinkBias?: number,
): { probs: Cell[]; sinkProb?: Cell } {
  const valid = row.filter((c) => !c.masked && Number.isFinite(c.v))
  const validIds = valid.map((c) => c.id)
  let maxV = sinkBias !== undefined ? sinkBias : -Infinity
  for (const c of valid) if (c.v > maxV) maxV = c.v
  const exps = row.map((c) => (c.masked || !Number.isFinite(c.v) ? 0 : Math.exp(c.v - maxV)))
  const sinkExp = sinkBias !== undefined ? Math.exp(sinkBias - maxV) : 0
  const denom = exps.reduce((a, b) => a + b, sinkExp)
  const rawDenom =
    (sinkBias !== undefined ? Math.exp(sinkBias) : 0) + valid.reduce((acc, c) => acc + Math.exp(c.v), 0)
  const useRaw = Number.isFinite(rawDenom) && rawDenom > 1e-6 && rawDenom < 1e4

  const probs = row.map((cell, j) => {
    const id = `${prefix}:${rowIdx}:${j}`
    if (cell.masked || !Number.isFinite(cell.v)) {
      return {
        id,
        v: 0,
        src: [cell.id],
        masked: true,
        tex: "\\exp(-\\infty) = 0",
      }
    }
    const p = denom > 0 ? exps[j] / denom : 0
    const tex = useRaw
      ? `\\frac{\\exp(${texNum(cell.v)})}{${texNum(rawDenom)}} = ${texNum(p, 3)}`
      : `\\frac{\\exp(${texNum(cell.v)} - ${texNum(maxV)})}{${texNum(denom)}} = ${texNum(p, 3)}`
    return {
      id,
      v: p,
      src: uniqueSrc(validIds),
      tex,
    }
  })

  if (sinkBias === undefined) return { probs }
  const sp = denom > 0 ? sinkExp / denom : 0
  const sinkProb: Cell = {
    id: `${prefix}:sink:${rowIdx}`,
    v: sp,
    src: uniqueSrc(validIds),
    tex: useRaw
      ? `\\frac{\\exp(${texNum(sinkBias)})}{${texNum(rawDenom)}} = ${texNum(sp, 3)}`
      : `\\frac{\\exp(${texNum(sinkBias)} - ${texNum(maxV)})}{${texNum(denom)}} = ${texNum(sp, 3)}`,
  }
  return { probs, sinkProb }
}

function softmaxMat(A: Mat, prefix: string, sinkBias?: number): { mat: Mat; sinks: Cell[] } {
  const mat: Mat = []
  const sinks: Cell[] = []
  for (let r = 0; r < A.length; r++) {
    const res = softmaxRow(A[r], prefix, r, sinkBias)
    mat.push(res.probs)
    if (res.sinkProb) sinks.push(res.sinkProb)
  }
  return { mat, sinks }
}

function rmsNormMat(A: Mat, prefix: string, mode: "head" | "layer", partner?: Mat): Mat {
  const eps = 1e-5
  if (mode === "head") {
    return A.map((row, r) => {
      const ms = row.reduce((s, c) => s + c.v * c.v, 0) / row.length
      const rms = Math.sqrt(ms + eps)
      const rowSrc = row.map((c) => c.id)
      return row.map((c, j) => {
        const v = c.v / rms
        return {
          id: `${prefix}:${r}:${j}`,
          v,
          src: rowSrc,
          tex: `\\frac{${texNum(c.v)}}{${texNum(rms)}} = ${texNum(v)}`,
        }
      })
    })
  }
  // layer-wide RMSNorm across concatenated heads for each token row
  return A.map((row, r) => {
    const fullRow = partner ? [...row, ...partner[r]] : row
    const ms = fullRow.reduce((s, c) => s + c.v * c.v, 0) / fullRow.length
    const rms = Math.sqrt(ms + eps)
    const rowSrc = fullRow.map((c) => c.id)
    return row.map((c, j) => {
      const v = c.v / rms
      return {
        id: `${prefix}:${r}:${j}`,
        v,
        src: rowSrc,
        tex: `\\frac{${texNum(c.v)}}{${texNum(rms)}} = ${texNum(v)}`,
      }
    })
  })
}

function applyRoPEMat(
  A: Mat,
  positions: number[],
  freqs: number[],
  prefix: string,
  ropeDims?: number,
  sign = 1,
): Mat {
  return A.map((row, r) => {
    const pos = positions[r]
    const limit = ropeDims ?? row.length
    const out: Cell[] = []
    for (let j = 0; j < row.length; j++) {
      if (j < limit && j % 2 === 0 && j + 1 < limit) {
        const pair = j >> 1
        const theta = sign * pos * freqs[pair % freqs.length]
        const cosT = Math.cos(theta)
        const sinT = Math.sin(theta)
        const x0 = row[j]
        const x1 = row[j + 1]
        const v0 = x0.v * cosT - x1.v * sinT
        const v1 = x0.v * sinT + x1.v * cosT
        const src = [x0.id, x1.id]
        out.push(
          {
            id: `${prefix}:${r}:${j}`,
            v: v0,
            src,
            tex: `${texFactor(x0.v)}\\cos(${texNum(theta)}) - ${texFactor(x1.v)}\\sin(${texNum(theta)}) = ${texNum(v0)}`,
          },
          {
            id: `${prefix}:${r}:${j + 1}`,
            v: v1,
            src,
            tex: `${texFactor(x0.v)}\\sin(${texNum(theta)}) + ${texFactor(x1.v)}\\cos(${texNum(theta)}) = ${texNum(v1)}`,
          },
        )
        j++
      } else {
        const c = row[j]
        out.push({
          id: `${prefix}:${r}:${j}`,
          v: c.v,
          src: [c.id],
          tex: `${texNum(c.v)}`,
        })
      }
    }
    return out
  })
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x))
}

function concatHorizontal(A: Mat, B: Mat, prefix: string): Mat {
  return A.map((row, r) => [
    ...row.map((c, j) => ({ id: `${prefix}:${r}:${j}`, v: c.v, src: [c.id], tex: texNum(c.v) })),
    ...B[r].map((c, j) => ({
      id: `${prefix}:${r}:${row.length + j}`,
      v: c.v,
      src: [c.id],
      tex: texNum(c.v),
    })),
  ])
}

function elementwiseMul(A: Mat, B: Mat, prefix: string): Mat {
  return A.map((row, r) =>
    row.map((c, j) => {
      const b = B[r][j]
      const v = c.v * b.v
      return {
        id: `${prefix}:${r}:${j}`,
        v,
        src: [c.id, b.id],
        tex: `${texFactor(c.v)}\\times${texFactor(b.v)} = ${texNum(v)}`,
      }
    }),
  )
}

function addMat(A: Mat, B: Mat, prefix: string): Mat {
  return A.map((row, r) =>
    row.map((c, j) => {
      const b = B[r][j]
      const v = c.v + b.v
      return {
        id: `${prefix}:${r}:${j}`,
        v,
        src: uniqueSrc([c.id, b.id]),
        tex: `${texNum(c.v)} + ${texFactor(b.v)} = ${texNum(v)}`,
      }
    }),
  )
}

// ============================================================================
// 1. Dense / GQA / MQA Scaled Dot-Product Attention
// ============================================================================

export type DenseHeadResult = {
  headIdx: number
  kvHeadIdx: number
  wQ: Mat
  wK: Mat
  wV: Mat
  q: Mat
  k: Mat
  v: Mat
  raw: Mat
  score: Mat
  prob: Mat
  unscaledProb: Mat
  scaledProb: Mat
  out: Mat
}

export type DenseResult = {
  tokens: readonly string[]
  query: number
  headIdx: number
  decode: boolean
  scaled: boolean
  rope: boolean
  kvGroups: number
  qkNorm: "head" | "layer" | "none"
  outputGate: boolean
  xFull: Mat
  input: Mat
  heads: [DenseHeadResult, DenseHeadResult]
  head: DenseHeadResult
  q: Mat
  k: Mat
  v: Mat
  raw: Mat
  score: Mat
  prob: Mat
  unscaledProb: Mat
  scaledProb: Mat
  out: Mat
  wQ: Mat
  wK: Mat
  wV: Mat
  wO: Mat
  merged: Mat
  gate: Mat
  gated: Mat
  y: Mat
}

export function computeDense(opts: {
  query: number
  head: number
  decode: boolean
  scaled: boolean
  rope: boolean
  kvGroups?: number
  qkNorm?: "head" | "layer" | "none"
  outputGate?: boolean
}): DenseResult {
  const query = clamp(Math.floor(opts.query), 0, TOKENS.length - 1)
  const headIdx = opts.head === 1 ? 1 : 0
  const kvGroups = opts.kvGroups === 1 ? 1 : 2
  const qkNorm = opts.qkNorm ?? "none"
  const outputGate = opts.outputGate ?? false

  const xFull = makeMat("x", seededValues(101, 6, 8, 0.9))
  const input: Mat = opts.decode ? [xFull[query]] : xFull
  const kInput: Mat = opts.decode ? xFull.slice(0, query + 1) : xFull
  const qPos = opts.decode ? [query] : [0, 1, 2, 3, 4, 5]
  const kPos = opts.decode ? Array.from({ length: query + 1 }, (_, i) => i) : [0, 1, 2, 3, 4, 5]

  const wQs: [Mat, Mat] = [
    makeMat("wq0", seededValues(201, 8, 4, 1.15)),
    makeMat("wq1", seededValues(202, 8, 4, 1.15)),
  ]
  const wK0 = makeMat("wk0", seededValues(301, 8, 4, 1.15))
  const wK1 = kvGroups === 1 ? wK0 : makeMat("wk1", seededValues(302, 8, 4, 1.15))
  const wV0 = makeMat("wv0", seededValues(401, 8, 4, 0.9))
  const wV1 = kvGroups === 1 ? wV0 : makeMat("wv1", seededValues(402, 8, 4, 0.9))
  const wO = makeMat("wo", seededValues(501, 8, 8, 0.7))
  const wG = makeMat("wg", seededValues(601, 8, 8, 0.85))

  const qRaw0 = matmul(input, wQs[0], "q0r")
  const qRaw1 = matmul(input, wQs[1], "q1r")
  const kRaw0 = matmul(kInput, wK0, "k0r")
  const kRaw1 = kvGroups === 1 ? kRaw0 : matmul(kInput, wK1, "k1r")
  const v0 = matmul(kInput, wV0, "v0")
  const v1 = kvGroups === 1 ? v0 : matmul(kInput, wV1, "v1")

  const normQ = (qA: Mat, qB: Mat, h: number): Mat =>
    qkNorm === "none" ? qA : rmsNormMat(qA, `q${h}n`, qkNorm, qB)
  const normK = (kA: Mat, kB: Mat, h: number): Mat =>
    qkNorm === "none" ? kA : rmsNormMat(kA, `k${h}n`, qkNorm, kB)

  const qNorm0 = normQ(qRaw0, qRaw1, 0)
  const qNorm1 = normQ(qRaw1, qRaw0, 1)
  const kNorm0 = normK(kRaw0, kRaw1, 0)
  const kNorm1 = kvGroups === 1 ? kNorm0 : normK(kRaw1, kRaw0, 1)

  const freqs = [0.65, 0.25]
  const buildHead = (h: number, wQ: Mat, wK: Mat, wV: Mat, qIn: Mat, kIn: Mat, v: Mat): DenseHeadResult => {
    const q = opts.rope ? applyRoPEMat(qIn, qPos, freqs, `q${h}`) : qIn
    const k = opts.rope ? applyRoPEMat(kIn, kPos, freqs, `k${h}`) : kIn
    const causalMask = opts.decode ? undefined : (r: number, c: number) => c > r
    const raw = matmul(q, k, `raw${h}`, { transposeB: true, causalMask })
    const scaledScore = scaleMat(raw, 0.5, `sc${h}`, "\\sqrt{4}")
    const score = opts.scaled ? scaledScore : scaleMat(raw, 1, `s${h}`)
    const prob = softmaxMat(score, `a${h}`).mat
    const unscaledProb = softmaxMat(raw, `au${h}`).mat
    const scaledProb = softmaxMat(scaledScore, `as${h}`).mat
    const out = matmul(prob, v, `o${h}`)
    return {
      headIdx: h,
      kvHeadIdx: kvGroups === 1 ? 0 : h,
      wQ,
      wK,
      wV,
      q,
      k,
      v,
      raw,
      score,
      prob,
      unscaledProb,
      scaledProb,
      out,
    }
  }

  const heads: [DenseHeadResult, DenseHeadResult] = [
    buildHead(0, wQs[0], wK0, wV0, qNorm0, kNorm0, v0),
    buildHead(1, wQs[1], wK1, wV1, qNorm1, kNorm1, v1),
  ]
  const head = heads[headIdx]
  const merged = concatHorizontal(heads[0].out, heads[1].out, "m")
  const gatePre = matmul(input, wG, "gp")
  const gate: Mat = gatePre.map((row, r) =>
    row.map((c, j) => {
      const v = sigmoid(c.v)
      return {
        id: `g:${r}:${j}`,
        v,
        src: [c.id],
        tex: `\\sigma(${texNum(c.v)}) = ${texNum(v)}`,
      }
    }),
  )
  const gated = outputGate ? elementwiseMul(gate, merged, "gt") : merged
  const y = matmul(gated, wO, "y")

  return {
    tokens: TOKENS,
    query,
    headIdx,
    decode: opts.decode,
    scaled: opts.scaled,
    rope: opts.rope,
    kvGroups,
    qkNorm,
    outputGate,
    xFull,
    input,
    heads,
    head,
    q: head.q,
    k: head.k,
    v: head.v,
    raw: head.raw,
    score: head.score,
    prob: head.prob,
    unscaledProb: head.unscaledProb,
    scaledProb: head.scaledProb,
    out: head.out,
    wQ: head.wQ,
    wK: head.wK,
    wV: head.wV,
    wO,
    merged,
    gate,
    gated,
    y,
  }
}

// ============================================================================
// 2. Online Softmax (FlashAttention Tiling)
// ============================================================================

export type OnlineSoftmaxStep = {
  blockIdx: number
  indices: number[]
  blockScores: Cell[]
  blockValues: Mat
  prevMax: number
  nextMax: number
  rescaleFactor: number
  denom: number
  acc: Cell[]
  out: Cell[]
}

export function computeOnlineSoftmax(scores: Cell[], values: Mat, blockSize = 2): OnlineSoftmaxStep[] {
  const stepSize = Math.max(1, Math.floor(blockSize))
  const d = values[0]?.length ?? 0
  const steps: OnlineSoftmaxStep[] = []
  let prevMax = -Infinity
  let denom = 0
  let accVals = Array.from({ length: d }, () => 0)
  let prevAccCells: Cell[] = []

  for (let start = 0, blockIdx = 0; start < scores.length; start += stepSize, blockIdx++) {
    const indices: number[] = []
    for (let i = start; i < Math.min(scores.length, start + stepSize); i++) indices.push(i)
    const blockScores = indices.map((i) => scores[i])
    const blockValues = indices.map((i) => values[i])

    let blockMax = -Infinity
    for (const s of blockScores) {
      if (!s.masked && Number.isFinite(s.v) && s.v > blockMax) blockMax = s.v
    }
    const nextMax = Math.max(prevMax, blockMax)
    const rescaleFactor =
      !Number.isFinite(prevMax) || !Number.isFinite(nextMax) ? 0 : Math.exp(prevMax - nextMax)

    const blockExps = blockScores.map((s) =>
      s.masked || !Number.isFinite(s.v) || !Number.isFinite(nextMax) ? 0 : Math.exp(s.v - nextMax),
    )
    const newDenom = denom * rescaleFactor + blockExps.reduce((a, b) => a + b, 0)

    const scoreSrcs = blockScores.map((s) => s.id)
    const newAccVals: number[] = []
    const acc: Cell[] = []
    const out: Cell[] = []

    for (let c = 0; c < d; c++) {
      let blockContrib = 0
      const termParts: string[] = []
      const src: string[] = [...scoreSrcs]
      if (prevAccCells[c]) {
        src.push(prevAccCells[c].id)
        if (rescaleFactor > 0) {
          termParts.push(`${texFactor(accVals[c])}\\times${texFactor(rescaleFactor)}`)
        }
      }
      for (let k = 0; k < indices.length; k++) {
        const w = blockExps[k]
        const vCell = blockValues[k][c]
        src.push(vCell.id)
        blockContrib += w * vCell.v
        if (w > 0) termParts.push(`${texNum(w)}\\times${texFactor(vCell.v)}`)
      }
      const val = accVals[c] * rescaleFactor + blockContrib
      newAccVals.push(val)
      const accId = `osm:acc:${blockIdx}:${c}`
      acc.push({
        id: accId,
        v: val,
        src: uniqueSrc(src),
        tex: `${termParts.length ? termParts.join(" + ") : "0"} = ${texNum(val)}`,
      })
      const outVal = newDenom > 0 ? val / newDenom : 0
      out.push({
        id: `osm:out:${blockIdx}:${c}`,
        v: outVal,
        src: [accId],
        tex: newDenom > 0 ? `\\frac{${texNum(val)}}{${texNum(newDenom)}} = ${texNum(outVal)}` : "0",
      })
    }

    steps.push({
      blockIdx,
      indices,
      blockScores,
      blockValues,
      prevMax,
      nextMax,
      rescaleFactor,
      denom: newDenom,
      acc,
      out,
    })

    prevMax = nextMax
    denom = newDenom
    accVals = newAccVals
    prevAccCells = acc
  }

  return steps
}

// ============================================================================
// 3. RoPE Geometry
// ============================================================================

export type RoPEResult = {
  queryPos: number
  keyPos: number
  freqIdx: number
  freq: number
  thetaM: number
  thetaN: number
  relTheta: number
  baseQAngle: number
  baseKAngle: number
  qAngle: number
  kAngle: number
  dotProduct: number
  qVec: [number, number]
  kVec: [number, number]
  qRot: [number, number]
  kRot: [number, number]
}

export function computeRoPE(opts: { queryPos: number; keyPos: number; freqIdx: number }): RoPEResult {
  const freqIdx = clamp(Math.floor(opts.freqIdx), 0, ROPE_FREQS.length - 1)
  const freq = ROPE_FREQS[freqIdx]
  const qVec: [number, number] = [0.92, 0.39]
  const kVec: [number, number] = [0.68, 0.73]
  const thetaM = opts.queryPos * freq
  const thetaN = opts.keyPos * freq
  const relTheta = (opts.queryPos - opts.keyPos) * freq

  const rot = (v: [number, number], th: number): [number, number] => [
    v[0] * Math.cos(th) - v[1] * Math.sin(th),
    v[0] * Math.sin(th) + v[1] * Math.cos(th),
  ]
  const qRot = rot(qVec, thetaM)
  const kRot = rot(kVec, thetaN)
  const baseQAngle = Math.atan2(qVec[1], qVec[0])
  const baseKAngle = Math.atan2(kVec[1], kVec[0])

  return {
    queryPos: opts.queryPos,
    keyPos: opts.keyPos,
    freqIdx,
    freq,
    thetaM,
    thetaN,
    relTheta,
    baseQAngle,
    baseKAngle,
    qAngle: baseQAngle + thetaM,
    kAngle: baseKAngle + thetaN,
    dotProduct: qRot[0] * kRot[0] + qRot[1] * kRot[1],
    qVec,
    kVec,
    qRot,
    kRot,
  }
}

// ============================================================================
// 4. Multi-head Latent Attention (MLA)
// ============================================================================

export type MLAResult = {
  tokens: readonly string[]
  query: number
  head: number
  decode: boolean
  absorb: boolean
  noPE: boolean
  coupledRope: boolean
  xQ: Mat
  xKV: Mat
  wDKV: Mat
  uK: Mat
  uV: Mat
  c: Mat
  qC: Mat
  k: Mat
  v: Mat
  kCoupled: Mat
  qAbsorbed: Mat
  contentExpand: Mat
  contentAbsorb: Mat
  content: Mat
  posBranch: {
    qR: Mat
    kR: Mat
    posScores: Mat
  }
  score: Mat
  prob: Mat
  outExpand: Mat
  mix: Mat
  outAbsorb: Mat
  out: Mat
  maxAbsorbDiff: number
}

export function computeMLA(opts: {
  query: number
  decode: boolean
  absorb: boolean
  noPE: boolean
  coupledRope: boolean
  head?: number
}): MLAResult {
  const query = clamp(Math.floor(opts.query), 0, TOKENS.length - 1)
  const head = opts.head === 1 ? 1 : 0
  const xFull = makeMat("mlax", seededValues(701, 6, 8, 0.85))
  const xQ: Mat = opts.decode ? [xFull[query]] : xFull
  const xKV: Mat = opts.decode ? xFull.slice(0, query + 1) : xFull
  const qPos = opts.decode ? [query] : [0, 1, 2, 3, 4, 5]
  const kPos = opts.decode ? Array.from({ length: query + 1 }, (_, i) => i) : [0, 1, 2, 3, 4, 5]

  const wDKV = makeMat("wdkv", seededValues(702, 8, 3, 0.9))
  const uK = makeMat("uk", seededValues(703 + head * 10, 3, 4, 0.95))
  const uV = makeMat("uv", seededValues(704 + head * 10, 3, 4, 0.9))
  const wQC = makeMat("wqc", seededValues(705 + head * 10, 8, 4, 0.95))
  const wQR = makeMat("wqr", seededValues(706 + head * 10, 8, 2, 0.9))
  const wKR = makeMat("wkr", seededValues(707, 8, 2, 0.9))

  const c = matmul(xKV, wDKV, "mlac")
  const qC = matmul(xQ, wQC, "mlaqc")
  const k = matmul(c, uK, "mlak")
  const v = matmul(c, uV, "mlav")

  // Coupled RoPE counterexample: rotates content k & q directly
  const qCoupled = applyRoPEMat(qC, qPos, [0.7, 0.25], "mlaqcp")
  const kCoupled = applyRoPEMat(k, kPos, [0.7, 0.25], "mlakcp")

  const causalMask = opts.decode ? undefined : (r: number, col: number) => col > r
  const contentExpandUnrotated = matmul(qC, k, "mlace", { transposeB: true })
  const contentExpandCoupled = matmul(qCoupled, kCoupled, "mlacc", { transposeB: true })
  const contentExpand = opts.coupledRope ? contentExpandCoupled : contentExpandUnrotated

  // Absorbed path: qAbsorbed = qC @ uK^T, contentAbsorb = qAbsorbed @ c^T
  const qAbsorbed = matmul(qC, uK, "mlaqa", { transposeB: true })
  const contentAbsorb = matmul(qAbsorbed, c, "mlaca", { transposeB: true })
  const content = opts.coupledRope
    ? contentExpandCoupled
    : opts.absorb
      ? contentAbsorb
      : contentExpandUnrotated

  // Decoupled RoPE (or NoPE shared key) branch
  const qRPre = matmul(xQ, wQR, "mlaqrp")
  const kRPre = matmul(xKV, wKR, "mlakrp")
  const qR = opts.noPE ? qRPre : applyRoPEMat(qRPre, qPos, [0.55], "mlaqr")
  const kR = opts.noPE ? kRPre : applyRoPEMat(kRPre, kPos, [0.55], "mlakr")
  const posScores = matmul(qR, kR, "mlap", { transposeB: true })

  const combine = (contentMat: Mat, prefix: string, includePos: boolean): Mat => {
    const raw = includePos ? addMat(contentMat, posScores, `${prefix}raw`) : contentMat
    const dTotal = includePos ? 6 : 4
    const invSqrt = 1 / Math.sqrt(dTotal)
    const divTex = `\\sqrt{${dTotal}}`
    return raw.map((row, r) =>
      row.map((cell, col) => {
        const id = `${prefix}:${r}:${col}`
        if (causalMask?.(r, col)) {
          return { id, v: -Infinity, src: [cell.id], masked: true, tex: "-\\infty" }
        }
        const val = cell.v * invSqrt
        return {
          id,
          v: val,
          src: [cell.id],
          tex: `\\frac{${texNum(cell.v)}}{${divTex}} = ${texNum(val)}`,
        }
      }),
    )
  }

  const scoreExpand = combine(contentExpand, "mlase", !opts.coupledRope)
  const scoreAbsorb = combine(contentAbsorb, "mlasa", !opts.coupledRope)
  const score = opts.absorb && !opts.coupledRope ? scoreAbsorb : scoreExpand

  const probExpand = softmaxMat(scoreExpand, "mlape").mat
  const probAbsorb = softmaxMat(scoreAbsorb, "mlapa").mat
  const prob = opts.absorb && !opts.coupledRope ? probAbsorb : probExpand

  const outExpand = matmul(probExpand, v, "mlaoe")
  const mix = matmul(probAbsorb, c, "mlamix")
  const outAbsorb = matmul(mix, uV, "mlaoa")

  let maxAbsorbDiff = 0
  for (let r = 0; r < outExpand.length; r++) {
    for (let col = 0; col < outExpand[r].length; col++) {
      const diff = Math.abs(outExpand[r][col].v - outAbsorb[r][col].v)
      if (diff > maxAbsorbDiff) maxAbsorbDiff = diff
    }
  }

  return {
    tokens: TOKENS,
    query,
    head,
    decode: opts.decode,
    absorb: opts.absorb,
    noPE: opts.noPE,
    coupledRope: opts.coupledRope,
    xQ,
    xKV,
    wDKV,
    uK,
    uV,
    c,
    qC,
    k,
    v,
    kCoupled,
    qAbsorbed,
    contentExpand,
    contentAbsorb,
    content,
    posBranch: { qR, kR, posScores },
    score,
    prob,
    outExpand,
    mix,
    outAbsorb,
    out: opts.absorb && !opts.coupledRope ? outAbsorb : outExpand,
    maxAbsorbDiff,
  }
}

// ============================================================================
// 5. Linear Attention & Gated Delta Rule (GDN / KDA)
// ============================================================================

export type DeltaStep = {
  t: number
  prev: Mat
  decay: Mat
  faded: Mat
  key: Mat
  value: Mat
  query: Mat
  pred: Mat
  err: Mat
  beta: Cell
  update: Mat
  state: Mat
  out: Mat
}

export type CausalLinearEquiv = {
  query: number
  qRow: Mat
  kMat: Mat
  vMat: Mat
  scores: Mat
  lhsOut: Mat
  state: Mat
  rhsOut: Mat
  maxDiff: number
}

function normalizedSeq(seed: number, len: number, d: number): number[][] {
  const raw = seededValues(seed, len, d, 1.0)
  return raw.map((row) => {
    const norm = Math.sqrt(row.reduce((s, x) => s + x * x, 0)) || 1
    return row.map((x) => Math.round((x / norm) * 100) / 100)
  })
}

export function computeDelta(opts: { channelDecay: boolean }): DeltaStep[] {
  const qs = normalizedSeq(801, 6, 4)
  const ks = normalizedSeq(802, 6, 4)
  const vs = seededValues(803, 6, 4, 0.9)
  const scalarAlphas = [0.78, 0.64, 0.85, 0.52, 0.72, 0.81]
  const channelAlphas = [
    [0.88, 0.42, 0.74, 0.31],
    [0.55, 0.91, 0.36, 0.79],
    [0.82, 0.48, 0.93, 0.29],
    [0.34, 0.76, 0.58, 0.86],
    [0.9, 0.39, 0.67, 0.45],
    [0.61, 0.84, 0.28, 0.92],
  ]
  const betas = [0.62, 0.74, 0.55, 0.81, 0.68, 0.59]

  let prev: Mat = makeMat(
    "ds0",
    Array.from({ length: 4 }, () => [0, 0, 0, 0]),
  )
  const steps: DeltaStep[] = []

  for (let t = 0; t < 6; t++) {
    const alphas = opts.channelDecay ? channelAlphas[t] : Array.from({ length: 4 }, () => scalarAlphas[t])
    const decay: Mat = alphas.map((a, i) => [{ id: `dalpha:${t}:${i}`, v: a, src: [], tex: texNum(a) }])
    const key: Mat = ks[t].map((v, i) => [{ id: `dk:${t}:${i}`, v, src: [] }])
    const value: Mat = vs[t].map((v, j) => [{ id: `dv:${t}:${j}`, v, src: [] }])
    const query: Mat = qs[t].map((v, i) => [{ id: `dq:${t}:${i}`, v, src: [] }])
    const beta: Cell = { id: `dbeta:${t}`, v: betas[t], src: [], tex: texNum(betas[t]) }

    const faded: Mat = prev.map((row, i) =>
      row.map((cell, j) => {
        const a = decay[i][0]
        const v = a.v * cell.v
        return {
          id: `dfade:${t}:${i}:${j}`,
          v,
          src: [a.id, cell.id],
          tex: `${texFactor(a.v)}\\times${texFactor(cell.v)} = ${texNum(v)}`,
        }
      }),
    )

    const pred: Mat = Array.from({ length: 4 }, (_, j) => {
      const col = faded.map((row) => row[j])
      const kVec = key.map((row) => row[0])
      return [dotRow(kVec, col, `dpred:${t}:${j}`)]
    })

    const err: Mat = Array.from({ length: 4 }, (_, j) => {
      const vc = value[j][0]
      const pc = pred[j][0]
      const v = vc.v - pc.v
      return [
        {
          id: `derr:${t}:${j}`,
          v,
          src: [vc.id, pc.id],
          tex: `${texNum(vc.v)} - ${texFactor(pc.v)} = ${texNum(v)}`,
        },
      ]
    })

    const update: Mat = Array.from({ length: 4 }, (_, i) =>
      Array.from({ length: 4 }, (_, j) => {
        const kc = key[i][0]
        const ec = err[j][0]
        const v = beta.v * kc.v * ec.v
        return {
          id: `dupd:${t}:${i}:${j}`,
          v,
          src: [beta.id, kc.id, ec.id],
          tex: `${texFactor(beta.v)}\\times${texFactor(kc.v)}\\times${texFactor(ec.v)} = ${texNum(v)}`,
        }
      }),
    )

    const state: Mat = Array.from({ length: 4 }, (_, i) =>
      Array.from({ length: 4 }, (_, j) => {
        const fc = faded[i][j]
        const uc = update[i][j]
        const v = fc.v + uc.v
        return {
          id: `dstate:${t}:${i}:${j}`,
          v,
          src: [fc.id, uc.id],
          tex: `${texNum(fc.v)} + ${texFactor(uc.v)} = ${texNum(v)}`,
        }
      }),
    )

    const out: Mat = Array.from({ length: 4 }, (_, j) => {
      const col = state.map((row) => row[j])
      const qVec = query.map((row) => row[0])
      return [dotRow(qVec, col, `dout:${t}:${j}`)]
    })

    steps.push({ t, prev, decay, faded, key, value, query, pred, err, beta, update, state, out })
    prev = state
  }

  return steps
}

export function computeCausalLinearEquiv(query: number): CausalLinearEquiv {
  const q = clamp(Math.floor(query), 0, TOKENS.length - 1)
  const qs = normalizedSeq(801, 6, 4)
  const ks = normalizedSeq(802, 6, 4)
  const vs = seededValues(803, 6, 4, 0.9)

  const qRow = makeMat("eqq", [qs[q]])
  const kMat = makeMat("eqk", ks.slice(0, q + 1))
  const vMat = makeMat("eqv", vs.slice(0, q + 1))

  const scores = matmul(qRow, kMat, "eqsc", { transposeB: true })
  const lhsOut = matmul(scores, vMat, "eqlhs")

  // state = K^T @ V = sum_{j<=q} k_j v_j^T (4x4)
  const state: Mat = Array.from({ length: 4 }, (_, i) =>
    Array.from({ length: 4 }, (_, j) => {
      const kCol = kMat.map((row) => row[i])
      const vCol = vMat.map((row) => row[j])
      return dotRow(kCol, vCol, `eqst:${i}:${j}`)
    }),
  )
  const rhsOut = matmul(qRow, state, "eqrhs")

  let maxDiff = 0
  for (let c = 0; c < 4; c++) {
    const diff = Math.abs(lhsOut[0][c].v - rhsOut[0][c].v)
    if (diff > maxDiff) maxDiff = diff
  }
  return { query: q, qRow, kMat, vMat, scores, lhsOut, state, rhsOut, maxDiff }
}

// ============================================================================
// 6. Dynamic Sparse Attention (DSA)
// ============================================================================

export type DSAHeadResult = {
  headIdx: number
  q: Mat
  scores: Mat
  prob: Mat
  sinkProb?: Cell
  out: Mat
  gate?: Mat
  gated?: Mat
}

export type DSAResult = {
  tokens: readonly string[]
  query: number
  layerIdx: number
  noPE: boolean
  reuseSource: number | null
  inLoop: boolean
  indexPool: boolean
  gatedMLA: boolean
  indexQ: Mat
  indexK: Mat
  dots: Mat
  relu: Mat
  headWeights: Mat
  scores: Mat
  topIds: number[]
  latentCache: Mat
  gathered: Mat
  heads: [DSAHeadResult, DSAHeadResult]
  loopLocalIds: number[]
  loopLocalKV: Mat | null
  loopJointProb: [Mat, Mat] | null
}

function reluMat(A: Mat, prefix: string): Mat {
  return A.map((row, r) =>
    row.map((c, j) => {
      const v = Math.max(0, c.v)
      return {
        id: `${prefix}:${r}:${j}`,
        v,
        src: [c.id],
        tex: `\\operatorname{ReLU}(${texNum(c.v)}) = ${texNum(v)}`,
      }
    }),
  )
}

export function topKIndices(scores: number[], k: number): number[] {
  const n = Math.min(k, scores.length)
  return scores
    .map((v, idx) => ({ v, idx }))
    .sort((a, b) => (b.v !== a.v ? b.v - a.v : a.idx - b.idx))
    .slice(0, n)
    .map((x) => x.idx)
    .sort((a, b) => a - b)
}

export function computeDSA(opts: {
  query: number
  layerIdx: number
  noPE: boolean
  reuseSource: number | null
  inLoop: boolean
  indexPool: boolean
  gatedMLA: boolean
}): DSAResult {
  const query = clamp(Math.floor(opts.query), 0, TOKENS.length - 1)
  const N = query + 1

  // Curated positive-leaning indexer embeddings so ReLU scores have clear non-negative winners
  const qBase = [
    [0.86, 0.42, -0.24],
    [-0.18, 0.84, 0.46],
    [0.52, -0.26, 0.78],
  ]
  const kBase = [
    [0.24, 0.18, 0.82],
    [0.91, 0.34, -0.15],
    [-0.45, 0.22, 0.16],
    [0.32, 0.88, 0.54],
    [0.76, -0.32, 0.64],
    [0.62, 0.58, 0.22],
  ]

  const indexQPre = makeMat("dsaiq0", qBase)
  const indexKPre = makeMat("dsaik0", kBase.slice(0, N))
  const indexQ = opts.noPE ? indexQPre : applyRoPEMat(indexQPre, [query, query, query], [0.22], "dsaiq", 2)
  const indexK = opts.noPE
    ? indexKPre
    : applyRoPEMat(
        indexKPre,
        Array.from({ length: N }, (_, i) => i),
        [0.22],
        "dsaik",
        2,
      )

  // Strictly positive head weights (> 0.15)
  const headWeights = makeMat("dsaw", [[0.58, 0.42, 0.36]])
  const dots = matmul(indexQ, indexK, "dsadot", { transposeB: true })
  const relu = reluMat(dots, "dsarelu")
  const scores = matmul(headWeights, relu, "dsasc")

  let topIds: number[]
  if (opts.indexPool && N >= 3) {
    // Pool completed pairs (0,1), (2,3), ... and select top completed pair + tail
    const completedGroups = Math.floor(N / 2)
    const groupScores: number[] = []
    for (let g = 0; g < completedGroups; g++) {
      groupScores.push(0.5 * (scores[0][2 * g].v + scores[0][2 * g + 1].v))
    }
    const bestG = topKIndices(groupScores, 1)[0]
    topIds = [2 * bestG, 2 * bestG + 1]
  } else {
    topIds = topKIndices(
      scores[0].map((c) => c.v),
      2,
    )
  }

  const latentCache = makeMat("dsac", seededValues(901, N, 3, 0.85))
  const gathered: Mat = topIds.map((tokIdx, r) =>
    latentCache[tokIdx].map((c, j) => ({
      id: `dsag:${r}:${j}`,
      v: c.v,
      src: [c.id, scores[0][tokIdx].id],
      tex: texNum(c.v),
    })),
  )

  const mainQs = [makeMat("dsamq0", [[0.92, -0.58, 0.44]]), makeMat("dsamq1", [[-0.64, 0.88, 0.72]])]
  const gateVecs = [makeMat("dsagate0", [[0.84, 0.62, 0.77]]), makeMat("dsagate1", [[0.58, 0.89, 0.66]])]

  const buildMainHead = (h: number): DSAHeadResult => {
    const q = mainQs[h]
    const sc = matmul(q, gathered, `dsahs${h}`, {
      transposeB: true,
      scale: 1 / Math.sqrt(3),
      divisorTex: "\\sqrt{3}",
    })
    const sm = softmaxMat(sc, `dsahp${h}`, opts.gatedMLA ? 0.35 : undefined)
    const out = matmul(sm.mat, gathered, `dsaho${h}`)
    const gate = opts.gatedMLA ? gateVecs[h] : undefined
    const gated = gate ? elementwiseMul(gate, out, `dsahg${h}`) : undefined
    return { headIdx: h, q, scores: sc, prob: sm.mat, sinkProb: sm.sinks[0], out, gate, gated }
  }

  const heads: [DSAHeadResult, DSAHeadResult] = [buildMainHead(0), buildMainHead(1)]

  const loopLocalIds = opts.inLoop
    ? Array.from({ length: Math.min(2, N) }, (_, i) => N - Math.min(2, N) + i)
    : []
  const loopLocalKV = opts.inLoop
    ? makeMat("dsaloc", seededValues(950 + opts.layerIdx, loopLocalIds.length, 3, 0.85))
    : null
  let loopJointProb: [Mat, Mat] | null = null
  if (opts.inLoop && loopLocalKV) {
    const banks: Mat = [...gathered, ...loopLocalKV]
    const p0 = softmaxMat(
      matmul(mainQs[0], banks, "dsalps0", {
        transposeB: true,
        scale: 1 / Math.sqrt(3),
        divisorTex: "\\sqrt{3}",
      }),
      "dsalpp0",
    ).mat
    const p1 = softmaxMat(
      matmul(mainQs[1], banks, "dsalps1", {
        transposeB: true,
        scale: 1 / Math.sqrt(3),
        divisorTex: "\\sqrt{3}",
      }),
      "dsalpp1",
    ).mat
    loopJointProb = [p0, p1]
  }

  return {
    tokens: TOKENS,
    query,
    layerIdx: opts.layerIdx,
    noPE: opts.noPE,
    reuseSource: opts.reuseSource,
    inLoop: opts.inLoop,
    indexPool: opts.indexPool,
    gatedMLA: opts.gatedMLA,
    indexQ,
    indexK,
    dots,
    relu,
    headWeights,
    scores,
    topIds,
    latentCache,
    gathered,
    heads,
    loopLocalIds,
    loopLocalKV,
    loopJointProb,
  }
}

// ============================================================================
// 7. Block Sparse Attention (MSA / QSA)
// ============================================================================

export type BlockInfo = {
  blockIdx: number
  tokenIds: number[]
  completed: boolean
  isLocal: boolean
}

export type BlockHeadResult = {
  headIdx: number
  q: Mat
  k: Mat
  v: Mat
  scores: Mat
  prob: Mat
  out: Mat
  gate?: Mat
  gated?: Mat
}

export type BlocksResult = {
  tokens: readonly string[]
  query: number
  mode: "msa" | "qsa"
  outputGate: boolean
  blockSize: number
  blocks: BlockInfo[]
  tokenScores: Mat
  compressedKeys: Mat
  blockScores: Mat
  selectedBlocks: number[]
  tailIds: number[]
  expandedIds: number[]
  heads: [BlockHeadResult, BlockHeadResult]
}

export function computeBlocks(opts: {
  query: number
  mode: "msa" | "qsa"
  outputGate: boolean
}): BlocksResult {
  const query = clamp(Math.floor(opts.query), 0, TOKENS.length - 1)
  const blockSize = 2
  const N = query + 1
  const curBlock = Math.floor(query / blockSize)
  const numBlocks = curBlock + 1

  const blocks: BlockInfo[] = Array.from({ length: numBlocks }, (_, b) => {
    const tokenIds: number[] = []
    for (let t = b * blockSize; t < Math.min(N, (b + 1) * blockSize); t++) tokenIds.push(t)
    return {
      blockIdx: b,
      tokenIds,
      completed: tokenIds.length === blockSize,
      isLocal: b === curBlock,
    }
  })

  const rawIdxQ = makeMat("blkiq", [[0.78, 0.56, 0.42]])
  const rawIdxK = makeMat(
    "blkik",
    [
      [0.84, 0.46, 0.28],
      [0.32, 0.24, 0.19],
      [0.18, 0.36, -0.22],
      [0.92, 0.64, 0.52],
      [0.44, 0.28, 0.31],
      [0.71, 0.59, 0.38],
    ].slice(0, N),
  )

  const tokDots = matmul(rawIdxQ, rawIdxK, "blktd", { transposeB: true })
  const tokenScores = reluMat(tokDots, "blkts")

  // QSA compresses each completed block into 1 index key (average of its 2 keys)
  const completedBlocks = blocks.filter((b) => b.completed)
  const compressedKeys: Mat = completedBlocks.map((b, r) =>
    [0, 1, 2].map((c) => {
      const a = rawIdxK[b.tokenIds[0]][c]
      const d = rawIdxK[b.tokenIds[1]][c]
      const v = 0.5 * (a.v + d.v)
      return {
        id: `blkck:${r}:${c}`,
        v,
        src: [a.id, d.id],
        tex: `\\frac{${texNum(a.v)} + ${texFactor(d.v)}}{2} = ${texNum(v)}`,
      }
    }),
  )

  let blockScores: Mat
  let selectedBlocks: number[]
  let tailIds: number[] = []

  if (opts.mode === "msa") {
    blockScores = [
      blocks.map((b) => {
        const members = b.tokenIds.map((t) => tokenScores[0][t])
        let best = members[0]
        for (const m of members) if (m.v > best.v) best = m
        return {
          id: `blkbs:0:${b.blockIdx}`,
          v: best.v,
          src: members.map((m) => m.id),
          tex: `\\max(${members.map((m) => texNum(m.v)).join(", ")}) = ${texNum(best.v)}`,
        }
      }),
    ]
    const pastBlocks = blocks.filter((b) => !b.isLocal)
    const pastTop = pastBlocks
      .map((b) => ({ idx: b.blockIdx, v: blockScores[0][b.blockIdx].v }))
      .sort((a, b) => (b.v !== a.v ? b.v - a.v : a.idx - b.idx))
      .slice(0, 1)
      .map((x) => x.idx)
    selectedBlocks = [...new Set([...pastTop, curBlock])].sort((a, b) => a - b)
  } else {
    const compDots = compressedKeys.length
      ? matmul(rawIdxQ, compressedKeys, "blkcd", { transposeB: true })
      : [[]]
    blockScores = compressedKeys.length ? reluMat(compDots, "blkbs") : [[]]
    const topComp = topKIndices(
      (blockScores[0] ?? []).map((c) => c.v),
      2,
    ).map((i) => completedBlocks[i].blockIdx)
    selectedBlocks = topComp
    const uncompleted = blocks.find((b) => !b.completed)
    tailIds = uncompleted ? [...uncompleted.tokenIds] : []
  }

  const expandedSet = new Set<number>(tailIds)
  for (const bIdx of selectedBlocks) {
    for (const t of blocks[bIdx].tokenIds) expandedSet.add(t)
  }
  const expandedIds = [...expandedSet].sort((a, b) => a - b)

  const kFull = makeMat("blkmk", seededValues(1001, N, 3, 0.9))
  const vFull = makeMat("blkmv", seededValues(1002, N, 3, 0.85))
  const kSel: Mat = expandedIds.map((t, r) =>
    kFull[t].map((c, j) => ({ id: `blksk:${r}:${j}`, v: c.v, src: [c.id], tex: texNum(c.v) })),
  )
  const vSel: Mat = expandedIds.map((t, r) =>
    vFull[t].map((c, j) => ({ id: `blksv:${r}:${j}`, v: c.v, src: [c.id], tex: texNum(c.v) })),
  )
  const qHeads = [makeMat("blkhq0", [[0.85, -0.44, 0.62]]), makeMat("blkhq1", [[-0.52, 0.91, 0.48]])]
  const gHeads = [makeMat("blkhg0", [[0.79, 0.64, 0.86]]), makeMat("blkhg1", [[0.62, 0.83, 0.71]])]

  const buildHead = (h: number): BlockHeadResult => {
    const q = qHeads[h]
    const sc = matmul(q, kSel, `blkhs${h}`, {
      transposeB: true,
      scale: 1 / Math.sqrt(3),
      divisorTex: "\\sqrt{3}",
    })
    const prob = softmaxMat(sc, `blkhp${h}`).mat
    const out = matmul(prob, vSel, `blkho${h}`)
    const gate = opts.outputGate ? gHeads[h] : undefined
    const gated = gate ? elementwiseMul(gate, out, `blkhgt${h}`) : undefined
    return { headIdx: h, q, k: kSel, v: vSel, scores: sc, prob, out, gate, gated }
  }

  return {
    tokens: TOKENS,
    query,
    mode: opts.mode,
    outputGate: opts.outputGate,
    blockSize,
    blocks,
    tokenScores,
    compressedKeys,
    blockScores,
    selectedBlocks,
    tailIds,
    expandedIds,
    heads: [buildHead(0), buildHead(1)],
  }
}

// ============================================================================
// 8. Compressed & Hierarchical Attention (CSA / HCA)
// ============================================================================

export type CompressionSlot = {
  slotIdx: number
  label: string
  prevRange: [number, number] | null
  currRange: [number, number]
  allRange: [number, number]
  selected: boolean
}

export type CompressionResult = {
  mode: "csa" | "hca"
  meanPool: boolean
  query: number
  sinkBias: number
  layerIdx: number
  stride: number
  slots: CompressionSlot[]
  pooling: {
    input: Mat
    logits: Mat
    weights: Mat
    pooled: Mat
  }
  indexProj: {
    latent: Mat
    indexKey: Mat
    scores: Mat
    topSlots: number[]
  }
  joint: {
    longScores: Mat
    winScores: Mat
    sinkBias: number
    longProb: Mat
    winProb: Mat
    sinkProb: Cell
    totalMass: number
  }
  inverseRope: {
    theta: number
    y: Mat
    out: Mat
  }
}

export function computeCompression(opts: {
  mode: "csa" | "hca"
  meanPool: boolean
  query: number
  sinkBias: number
  layerIdx: number
}): CompressionResult {
  const isCSA = opts.mode === "csa"
  const stride = isCSA ? 4 : 128

  // 4 compressed slots C0..C3 (CSA uses overlapping preceding group W_A + current group W_B; HCA is non-overlapping)
  const latent = makeMat("cmplat", [
    [0.52, 0.38, -0.21, 0.64],
    [0.88, 0.62, 0.44, -0.18],
    [0.31, -0.25, 0.56, 0.41],
    [0.74, 0.49, 0.35, 0.72],
  ])
  const wIdxK = makeMat("cmpwk", [
    [0.82, 0.24, -0.15],
    [0.35, 0.78, 0.22],
    [-0.12, 0.41, 0.85],
    [0.48, -0.19, 0.61],
  ])
  const indexKey = matmul(latent, wIdxK, "cmpik")
  const idxQ = makeMat("cmpiq", [[0.84, 0.66, 0.42]])
  const rawIdxScores = matmul(idxQ, indexKey, "cmpid", { transposeB: true })
  const scores = reluMat(rawIdxScores, "cmpis")
  const topSlots = isCSA
    ? topKIndices(
        scores[0].map((c) => c.v),
        2,
      )
    : [0, 1, 2, 3]

  const slots: CompressionSlot[] = [0, 1, 2, 3].map((s) => {
    const start = s * stride
    const end = (s + 1) * stride - 1
    const prevRange: [number, number] | null = isCSA && s > 0 ? [(s - 1) * stride, s * stride - 1] : null
    const allRange: [number, number] = prevRange ? [prevRange[0], end] : [start, end]
    return {
      slotIdx: s,
      label: `${isCSA ? "C" : "H"}${s}`,
      prevRange,
      currRange: [start, end],
      allRange,
      selected: topSlots.includes(s),
    }
  })

  // Channel-wise gated Softmax pooling for slot C1 (4 tokens x 4 channels)
  const poolInput = makeMat("pIn", [
    [0.24, -0.18, 0.42, 0.15],
    [0.92, 0.14, -0.22, 0.86],
    [-0.16, 0.88, 0.31, -0.12],
    [0.35, 0.22, 0.94, 0.44],
  ])
  const poolLogits = makeMat("pLog", [
    [-0.45, -0.62, 0.12, -0.58],
    [1.85, -0.24, -0.55, 1.64],
    [-0.72, 1.92, 0.18, -0.84],
    [0.14, 0.08, 1.78, 0.36],
  ])

  const weights: Mat = Array.from({ length: 4 }, () => [])
  for (let c = 0; c < 4; c++) {
    if (opts.meanPool) {
      for (let r = 0; r < 4; r++) {
        weights[r][c] = {
          id: `pw:${r}:${c}`,
          v: 0.25,
          src: [poolLogits[r][c].id],
          tex: "\\frac{1}{4} = 0.25",
        }
      }
    } else {
      const col = [0, 1, 2, 3].map((r) => poolLogits[r][c])
      const { probs } = softmaxRow(col, `pwc${c}`, 0)
      for (let r = 0; r < 4; r++) {
        weights[r][c] = { ...probs[r], id: `pw:${r}:${c}` }
      }
    }
  }
  const pooled: Mat = [
    [0, 1, 2, 3].map((c) => {
      const wCol = [0, 1, 2, 3].map((r) => weights[r][c])
      const xCol = [0, 1, 2, 3].map((r) => poolInput[r][c])
      return dotRow(wCol, xCol, `ppool:0:${c}`)
    }),
  ]

  // Joint Softmax: selected long slots + 2 window tokens + Attention Sink
  const longScores: Mat = [
    topSlots.map((slotIdx, i) => ({
      id: `jls:0:${i}`,
      v: Math.round((0.85 + 0.55 * scores[0][slotIdx].v) * 100) / 100,
      src: [scores[0][slotIdx].id],
      tex: texNum(0.85 + 0.55 * scores[0][slotIdx].v),
    })),
  ]
  const winScores = makeMat("jws", [[1.48, 1.12]])
  const combinedRow = [...longScores[0], ...winScores[0]]
  const { probs: jointProbs, sinkProb } = softmaxRow(combinedRow, "jp", 0, opts.sinkBias)
  const kLong = longScores[0].length
  const longProb: Mat = [jointProbs.slice(0, kLong)]
  const winProb: Mat = [jointProbs.slice(kLong)]
  const totalMass = jointProbs.reduce((acc, c) => acc + c.v, 0) + (sinkProb?.v ?? 0)

  // Inverse RoPE: rotate dims (0, 1) by -theta, keep dims (2, 3) unchanged
  const theta = ((opts.query % 8) + 1) * 0.42
  const yVec = makeMat("iry", [[0.78, -0.46, 0.54, 0.31]])
  const irOut = applyRoPEMat(yVec, [1], [theta], "iro", 2, -1)

  return {
    mode: opts.mode,
    meanPool: opts.meanPool,
    query: opts.query,
    sinkBias: opts.sinkBias,
    layerIdx: opts.layerIdx,
    stride,
    slots,
    pooling: { input: poolInput, logits: poolLogits, weights, pooled },
    indexProj: { latent, indexKey, scores, topSlots },
    joint: {
      longScores,
      winScores,
      sinkBias: opts.sinkBias,
      longProb,
      winProb,
      sinkProb: sinkProb!,
      totalMass,
    },
    inverseRope: {
      theta,
      y: yVec,
      out: irOut,
    },
  }
}

// ============================================================================
// 9. Sliding Window Attention (SWA) & Ring Buffer
// ============================================================================

export type RingSlot = {
  slot: number
  token: number | null
  isCurrent: boolean
  overwrote: number | null
}

export type SWAResult = {
  query: number
  contextLen: number
  windowSize: number
  start: number
  end: number
  visibleCount: number
  ringSlot: number
  overwritten: number | null
  ringSlots: RingSlot[]
  joint: {
    tokenIds: number[]
    winScores: Mat
    sinkBias: number
    winProb: Mat
    sinkProb: Cell
    totalMass: number
  }
}

export function computeSWA(opts: {
  query: number
  contextLen: number
  windowSize: number
  sinkBias: number
}): SWAResult {
  const windowSize = Math.max(1, Math.floor(opts.windowSize))
  const contextLen = Math.max(1, Math.floor(opts.contextLen))
  const query = clamp(Math.floor(opts.query), 0, contextLen - 1)
  const start = Math.max(0, query + 1 - windowSize)
  const end = query
  const visibleCount = end - start + 1
  const ringSlot = query % windowSize
  const overwritten = query >= windowSize ? query - windowSize : null

  const displayCap = Math.min(windowSize, 16)
  const ringSlots: RingSlot[] = Array.from({ length: displayCap }, (_, slot) => {
    // Map representative physical ring slots
    const mappedSlot = windowSize <= 16 ? slot : Math.floor((slot * windowSize) / displayCap)
    let token: number | null = null
    if (visibleCount >= windowSize) {
      const offset = (query - mappedSlot + windowSize) % windowSize
      token = query - offset
    } else if (mappedSlot <= query) {
      token = mappedSlot
    }
    const isCurrent = mappedSlot === ringSlot
    return {
      slot: mappedSlot,
      token,
      isCurrent,
      overwrote: isCurrent && overwritten !== null ? overwritten : null,
    }
  })

  const sampleCount = Math.min(visibleCount, 6)
  const tokenIds = Array.from({ length: sampleCount }, (_, i) => end - sampleCount + 1 + i)
  const winScores = makeMat("swas", [
    tokenIds.map((t, i) => {
      const recency = (i + 1) / sampleCount
      const wave = Math.sin(t * 1.1 + 0.4) * 0.45
      return Math.round((0.55 + recency * 0.85 + wave) * 100) / 100
    }),
  ])
  const { probs, sinkProb } = softmaxRow(winScores[0], "swap", 0, opts.sinkBias)
  const totalMass = probs.reduce((a, c) => a + c.v, 0) + (sinkProb?.v ?? 0)

  return {
    query,
    contextLen,
    windowSize,
    start,
    end,
    visibleCount,
    ringSlot,
    overwritten,
    ringSlots,
    joint: {
      tokenIds,
      winScores,
      sinkBias: opts.sinkBias,
      winProb: [probs],
      sinkProb: sinkProb!,
      totalMass,
    },
  }
}

// ============================================================================
// 10. CSA2 Cross-Layer KV Sharing & Candidate Pool Re-Selection
// ============================================================================

export type CSA2Result = {
  query: number
  ratio: number
  ownerLayer: number
  reindexLayer: number | null
  currentLayer: number
  sinkBias: number
  positions: number[]
  blocks: [number, number][]
  indexK: Mat
  ownerIndexQ: Mat
  ownerHeadWeights: Mat
  ownerScores: Mat
  ownerTop2: number[]
  ownerMainProb: Mat
  blockMax: Mat
  candidateBlocks: number[]
  candidatePool: number[]
  reindexIndexQ: Mat
  reindexHeadWeights: Mat
  reindexScores: Mat
  reindexTop2: number[]
  reindexMainProb: Mat
  reuseTop2: number[]
  reuseMainProb: Mat
  joint: {
    longScores: Mat
    winScores: Mat
    sinkBias: number
    longProb: Mat
    winProb: Mat
    sinkProb: Cell
    totalMass: number
  }
  inverseRope: {
    theta: number
    y: Mat
    out: Mat
  }
}

export function computeCSA2(opts: {
  query: number
  ratio: number
  ownerLayer: number
  reindexLayer: number | null
  currentLayer: number
  sinkBias: number
}): CSA2Result {
  const positions = [0, 1, 2, 3, 4, 5, 6, 7]
  const blocks: [number, number][] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
  ]

  // 8 long KV index keys (8x3) carefully designed so:
  // - L_owner scores pick #2 (B1) and #4 (B2) as ownerTop2
  // - Block maxima pick B1=[2,3] and B2=[4,5] as candidatePool=[2,3,4,5]
  // - Position #3 (NOT in ownerTop2!) enters candidatePool via block neighbor #2
  // - L_reindex's own Q scores #3 highest inside candidatePool -> picks #3 in reindexTop2!
  const indexK = makeMat("c2k", [
    [0.26, 0.14, 0.22], // #0 (B0)
    [0.18, 0.21, 0.15], // #1 (B0)
    [1.18, 0.16, 0.12], // #2 (B1) - owner #1
    [0.24, 1.24, 0.18], // #3 (B1) - low for owner, #1 for reindex!
    [0.92, 0.14, 0.34], // #4 (B2) - owner #2
    [0.28, 0.88, 0.72], // #5 (B2) - #2 for reindex!
    [0.44, 0.22, 0.28], // #6 (B3)
    [0.31, 0.18, 0.25], // #7 (B3)
  ])

  const ownerIndexQ = makeMat("c2oq", [
    [1.05, 0.12, 0.22],
    [0.72, 0.18, 0.16],
  ])
  const ownerHeadWeights = makeMat("c2ow", [[0.72, 0.48]])
  const ownerRelu = reluMat(matmul(ownerIndexQ, indexK, "c2od", { transposeB: true }), "c2or")
  const ownerScores = matmul(ownerHeadWeights, ownerRelu, "c2os")
  const ownerTop2 = topKIndices(
    ownerScores[0].map((c) => c.v),
    2,
  )

  const blockMax: Mat = [
    blocks.map(([a, b], bIdx) => {
      const ca = ownerScores[0][a]
      const cb = ownerScores[0][b]
      const v = Math.max(ca.v, cb.v)
      return {
        id: `c2bm:0:${bIdx}`,
        v,
        src: [ca.id, cb.id],
        tex: `\\max(${texNum(ca.v)}, ${texNum(cb.v)}) = ${texNum(v)}`,
      }
    }),
  ]

  const candidateBlocks = topKIndices(
    blockMax[0].map((c) => c.v),
    2,
  )
  const candidatePool = candidateBlocks.flatMap((bIdx) => blocks[bIdx]).sort((a, b) => a - b)

  // L_reindex scores ONLY inside candidatePool (4 positions)
  const reindexIndexQ = makeMat("c2rq", [
    [0.14, 1.08, 0.36],
    [0.12, 0.76, 0.64],
  ])
  const reindexHeadWeights = makeMat("c2rw", [[0.68, 0.52]])
  const candK: Mat = candidatePool.map((pos, r) =>
    indexK[pos].map((c, j) => ({ id: `c2ck:${r}:${j}`, v: c.v, src: [c.id], tex: texNum(c.v) })),
  )
  const reindexRelu = reluMat(matmul(reindexIndexQ, candK, "c2rd", { transposeB: true }), "c2rr")
  const reindexCandScores = matmul(reindexHeadWeights, reindexRelu, "c2rcs")

  // Present full 1x8 reindexScores where non-candidate positions are masked (-Infinity -> skipped)
  const reindexScores: Mat = [
    positions.map((pos) => {
      const poolIdx = candidatePool.indexOf(pos)
      if (poolIdx === -1) {
        return {
          id: `c2rs:0:${pos}`,
          v: 0,
          src: [],
          masked: true,
          tex: "0",
        }
      }
      const cell = reindexCandScores[0][poolIdx]
      return {
        id: `c2rs:0:${pos}`,
        v: cell.v,
        src: [cell.id],
        tex: cell.tex,
      }
    }),
  ]

  const reindexTop2Local = topKIndices(
    reindexCandScores[0].map((c) => c.v),
    2,
  )
  const reindexTop2 = reindexTop2Local.map((i) => candidatePool[i]).sort((a, b) => a - b)

  // Shared long KV representations (8x3) owned by L_owner
  const longKV = makeMat("c2kv", [
    [0.35, -0.22, 0.48],
    [-0.18, 0.52, 0.31],
    [0.86, -0.41, 0.29],
    [-0.32, 0.94, 0.42],
    [0.64, 0.28, -0.51],
    [0.72, -0.68, 0.55],
    [0.22, 0.41, 0.62],
    [-0.44, 0.36, 0.27],
  ])

  const gatherKV = (ids: number[], prefix: string): Mat =>
    ids.map((pos, r) => longKV[pos].map((c, j) => ({ id: `${prefix}:${r}:${j}`, v: c.v, src: [c.id] })))

  const ownerMainQ = makeMat("c2omq", [[0.84, -0.35, 0.52]])
  const reindexMainQ = makeMat("c2rmq", [[-0.42, 0.96, 0.34]])
  const reuseMainQ = makeMat("c2umq", [[0.91, -0.74, 0.68]])

  const ownerMainProb = softmaxMat(
    matmul(ownerMainQ, gatherKV(ownerTop2, "c2okv"), "c2oms", { transposeB: true }),
    "c2omp",
  ).mat
  const reindexMainProb = softmaxMat(
    matmul(reindexMainQ, gatherKV(reindexTop2, "c2rkv"), "c2rms", { transposeB: true }),
    "c2rmp",
  ).mat
  const reuseTop2 = [...reindexTop2]
  const reuseMainProb = softmaxMat(
    matmul(reuseMainQ, gatherKV(reuseTop2, "c2ukv"), "c2ums", { transposeB: true }),
    "c2ump",
  ).mat

  // Joint Window + Long + Sink
  const activeLongScores = matmul(
    opts.currentLayer === opts.ownerLayer
      ? ownerMainQ
      : opts.currentLayer === opts.reindexLayer
        ? reindexMainQ
        : reuseMainQ,
    gatherKV(opts.currentLayer === opts.ownerLayer ? ownerTop2 : reuseTop2, "c2jkv"),
    "c2jls",
    { transposeB: true },
  )
  const winScores = makeMat("c2jws", [[1.36, 1.04]])
  const { probs: jointProbs, sinkProb } = softmaxRow(
    [...activeLongScores[0], ...winScores[0]],
    "c2jp",
    0,
    opts.sinkBias,
  )
  const longProb: Mat = [jointProbs.slice(0, 2)]
  const winProb: Mat = [jointProbs.slice(2)]
  const totalMass = jointProbs.reduce((acc, c) => acc + c.v, 0) + (sinkProb?.v ?? 0)

  const theta = ((opts.query % 8) + 1) * 0.38
  const yVec = makeMat("c2iry", [[0.82, 0.34, -0.48, 0.61]])
  const irOut = applyRoPEMat(yVec, [1], [theta], "c2iro", 2, -1)

  return {
    query: opts.query,
    ratio: opts.ratio,
    ownerLayer: opts.ownerLayer,
    reindexLayer: opts.reindexLayer,
    currentLayer: opts.currentLayer,
    sinkBias: opts.sinkBias,
    positions,
    blocks,
    indexK,
    ownerIndexQ,
    ownerHeadWeights,
    ownerScores,
    ownerTop2,
    ownerMainProb,
    blockMax,
    candidateBlocks,
    candidatePool,
    reindexIndexQ,
    reindexHeadWeights,
    reindexScores,
    reindexTop2,
    reindexMainProb,
    reuseTop2,
    reuseMainProb,
    joint: {
      longScores: activeLongScores,
      winScores,
      sinkBias: opts.sinkBias,
      longProb,
      winProb,
      sinkProb: sinkProb!,
      totalMass,
    },
    inverseRope: {
      theta,
      y: yVec,
      out: irOut,
    },
  }
}
