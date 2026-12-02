/**
 * The "messy data" epilogue: a real, overlapping dataset (public/data/messy.json, written by
 * training/train_messy.py) and one network trained on it far past its best point.
 *
 * Points are stored as one buffer: the training points first, then the validation points.
 */
import { compileNet, forwardAll, forwardFrom, headLogit, sigmoid, type CompiledNet } from "./mlp";
import { clamp, extentOf, lerpBuffers, lerpExtent } from "./geometry";
import type { Extent, Line, NetParams } from "./types";

export interface MessyFrame {
  step: number;
  trainAcc: number;
  valAcc: number;
  params: NetParams;
}

export interface MessyDepthResult {
  blocks: number;
  trainAcc: number;
  valAcc: number;
  bestVal: number;
  bestStep: number;
  params: NetParams;
}

export interface MessyData {
  meta: {
    dataset: string;
    source: string;
    features: [string, string];
    classNames: [string, string];
    featureMean: number[];
    featureStd: number[];
    nTrain: number;
    nVal: number;
    seed: number;
    learningRate: number;
    steps: number;
    hidden: number;
    line: { trainAcc: number; valAcc: number };
  };
  data: {
    train: { x: number[][]; y: number[] };
    val: { x: number[][]; y: number[] };
  };
  run: { blocks: number; frames: MessyFrame[]; bestVal: number; bestStep: number };
  depth: MessyDepthResult[];
}

export function isMessyData(value: unknown): value is MessyData {
  const v = value as MessyData;
  return Boolean(
    v &&
      Array.isArray(v.data?.train?.x) &&
      Array.isArray(v.data?.val?.x) &&
      v.data.train.x.length === v.data.train.y.length &&
      v.data.val.x.length === v.data.val.y.length &&
      v.run?.frames?.length &&
      Array.isArray(v.depth),
  );
}

/** Index of the frame with the highest validation accuracy (earliest one on ties). */
export function bestFrameIndex(frames: readonly { valAcc: number }[]): number {
  let best = 0;
  frames.forEach((f, i) => {
    if (f.valAcc > frames[best].valAcc) best = i;
  });
  return best;
}

/**
 * Points whose neighbourhood mostly belongs to the other class: the contested zone where
 * no smooth boundary can be right about everyone. Uses the k nearest other points.
 */
export function contestedMask(points: Float32Array, labels: readonly number[], k: number): Uint8Array {
  const n = labels.length;
  const kk = Math.min(k, n - 1);
  const out = new Uint8Array(n);
  const dist = new Float64Array(n);
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      dist[j] = j === i ? Infinity : (points[2 * i] - points[2 * j]) ** 2 + (points[2 * i + 1] - points[2 * j + 1]) ** 2;
    }
    order.sort((a, b) => dist[a] - dist[b]);
    let same = 0;
    for (let m = 0; m < kk; m++) if (labels[order[m]] === labels[i]) same++;
    out[i] = same * 2 < kk ? 1 : 0;
  }
  return out;
}

/** 1 where the network's prediction disagrees with the label. `last` holds the final 2D representation. */
export function wrongPredictions(net: CompiledNet, last: Float32Array, labels: readonly number[]): Uint8Array {
  const out = new Uint8Array(labels.length);
  for (let i = 0; i < labels.length; i++) {
    const predicted = headLogit(net, last[2 * i], last[2 * i + 1]) > 0 ? 1 : 0;
    out[i] = predicted === labels[i] ? 0 : 1;
  }
  return out;
}

/** p(class 1) on a res x res lattice over `ext` in layer-`layer` coordinates (row 0 = top). */
export function probabilityField(net: CompiledNet, layer: number, ext: Extent, res: number): Float32Array {
  const out = new Float32Array(res * res);
  for (let j = 0; j < res; j++) {
    const y = ext.cy + ext.half - ((j + 0.5) / res) * 2 * ext.half;
    for (let i = 0; i < res; i++) {
      const x = ext.cx - ext.half + ((i + 0.5) / res) * 2 * ext.half;
      const [hx, hy] = forwardFrom(net, layer, x, y);
      out[j * res + i] = sigmoid(headLogit(net, hx, hy));
    }
  }
  return out;
}

/** Straight grid lines every `spacing` units across a square extent, each sampled `samples` times. */
export function gridLines(ext: Extent, spacing: number, samples: number): Float32Array[] {
  const lines: Float32Array[] = [];
  for (let axis = 0; axis < 2; axis++) {
    const center = axis === 0 ? ext.cx : ext.cy;
    const other = axis === 0 ? ext.cy : ext.cx;
    const first = Math.ceil((center - ext.half) / spacing) * spacing;
    for (let v = first; v <= center + ext.half; v += spacing) {
      const line = new Float32Array(samples * 2);
      for (let s = 0; s < samples; s++) {
        line[2 * s + axis] = v;
        line[2 * s + 1 - axis] = other - ext.half + (2 * ext.half * s) / (samples - 1);
      }
      lines.push(line);
    }
  }
  return lines;
}

/** The final classifier is a straight line in the last 2D space: w·h + b = 0. */
export const headLine = (net: CompiledNet): Line => ({ a: net.head.w0, b: net.head.w1, c: net.head.b });

/** In verdict coordinates the final line is always the vertical axis, class 1 to the right. */
export const VERDICT_LINE: Line = { a: 1, b: 0, c: 0 };

/**
 * A readable view of the last 2D space. An overfit network stretches it to hundreds of units,
 * so we rotate it until the final line is vertical (x = signed distance to the line, y = position
 * along it) and compress both distances with asinh. Every point keeps its side of the line.
 */
export function toVerdictSpace(net: CompiledNet, last: Float32Array, scale = 1): Float32Array {
  const { w0, w1, b } = net.head;
  const norm = Math.hypot(w0, w1) || 1;
  const out = new Float32Array(last.length);
  for (let i = 0; i < last.length; i += 2) {
    const x = last[i];
    const y = last[i + 1];
    out[i] = Math.asinh((w0 * x + w1 * y + b) / norm / scale);
    out[i + 1] = Math.asinh((-w1 * x + w0 * y) / norm / scale);
  }
  return out;
}

export interface MessyModel {
  readonly data: MessyData;
  /** Training labels first, then validation labels. */
  readonly labels: number[];
  readonly nTrain: number;
  /** 1 for validation points. */
  readonly isVal: Uint8Array;
  readonly frames: MessyFrame[];
  readonly bestFrame: number;
  readonly inputExtent: Extent;
  /** Points in the contested zone (computed in the input space, over all points). */
  readonly contested: Uint8Array;
  net(frame: number): CompiledNet;
  /** All points at every layer for an exact frame. */
  reps(frame: number): Float32Array[];
  positionsAt(frame: number, layer: number): Float32Array;
  gridAt(frame: number, layer: number): Float32Array[];
  extentAt(frame: number, layer: number): Extent;
  field(frame: number, layer: number, ext: Extent, res: number): Float32Array;
  wrongAt(frame: number): Uint8Array;
  /** All points in verdict coordinates (see toVerdictSpace), blended between frames. */
  verdictAt(frame: number): Float32Array;
  verdictGridAt(frame: number): Float32Array[];
  verdictExtentAt(frame: number): Extent;
  depthNet(index: number): CompiledNet;
  depthField(index: number, res: number): Float32Array;
}

const GRID_SPACING = 0.5;
const GRID_SAMPLES = 80;
const CONTESTED_K = 15;
const FIELD_CACHE_LIMIT = 300;

export function createMessyModel(data: MessyData): MessyModel {
  const { train, val } = data.data;
  const nTrain = train.y.length;
  const labels = [...train.y, ...val.y];
  const isVal = Uint8Array.from(labels, (_, i) => (i < nTrain ? 0 : 1));
  const input = Float32Array.from([...train.x.flat(), ...val.x.flat()]);
  const frames = data.run.frames;
  const last = frames.length - 1;
  const inputExtent = extentOf([input], 0.06);
  const inputGrid = gridLines(inputExtent, GRID_SPACING, GRID_SAMPLES);

  const nets = new Map<number, CompiledNet>();
  const repCache = new Map<number, Float32Array[]>();
  const gridCache = new Map<number, Float32Array[][]>();
  const extentCache = new Map<number, Extent[]>();
  const wrongCache = new Map<number, Uint8Array>();
  const verdictCache = new Map<number, Float32Array>();
  const verdictGridCache = new Map<number, Float32Array[]>();
  const verdictExtentCache = new Map<number, Extent>();
  const fieldCache = new Map<string, Float32Array>();
  const depthNets = data.depth.map((d) => compileNet(d.params, true));
  let contested: Uint8Array | null = null;

  const exact = (f: number) => clamp(Math.round(f), 0, last);
  const memo = <T>(cache: Map<number, T>, f: number, make: (f: number) => T): T => {
    const key = exact(f);
    let hit = cache.get(key);
    if (!hit) {
      hit = make(key);
      cache.set(key, hit);
    }
    return hit;
  };

  const net = (f: number) => memo(nets, f, (k) => compileNet(frames[k].params, true));
  const reps = (f: number) => memo(repCache, f, (k) => forwardAll(net(k), input));
  const grids = (f: number) =>
    memo(gridCache, f, (k) => {
      const perLine = inputGrid.map((line) => forwardAll(net(k), line));
      return perLine[0].map((_, layer) => perLine.map((layers) => layers[layer]));
    });
  const extents = (f: number) =>
    memo(extentCache, f, (k) => reps(k).map((r, layer) => (layer === 0 ? inputExtent : extentOf([r], 0.1))));
  const lastOf = <T>(arr: T[]): T => arr[arr.length - 1];
  const verdicts = (f: number) => memo(verdictCache, f, (k) => toVerdictSpace(net(k), lastOf(reps(k))));
  const verdictGrids = (f: number) =>
    memo(verdictGridCache, f, (k) => lastOf(grids(k)).map((line) => toVerdictSpace(net(k), line)));
  const verdictExtents = (f: number) => memo(verdictExtentCache, f, (k) => extentOf([verdicts(k)], 0.1));

  /** Blend any per-frame value between the two neighbouring frames. */
  function between<T>(frame: number, pick: (f: number) => T, mix: (a: T, b: T, t: number) => T): T {
    const fc = clamp(frame, 0, last);
    const f0 = Math.floor(fc);
    const f1 = Math.min(f0 + 1, last);
    return mix(pick(f0), pick(f1), fc - f0);
  }

  function cachedField(key: string, make: () => Float32Array): Float32Array {
    let hit = fieldCache.get(key);
    if (!hit) {
      if (fieldCache.size > FIELD_CACHE_LIMIT) fieldCache.clear();
      hit = make();
      fieldCache.set(key, hit);
    }
    return hit;
  }

  return {
    data,
    labels,
    nTrain,
    isVal,
    frames,
    bestFrame: bestFrameIndex(frames),
    inputExtent,
    get contested() {
      contested ??= contestedMask(input, labels, CONTESTED_K);
      return contested;
    },
    net,
    reps,
    positionsAt: (frame, layer) => between(frame, (f) => reps(f)[layer], lerpBuffers),
    gridAt: (frame, layer) =>
      between(
        frame,
        (f) => grids(f)[layer],
        (a, b, t) => a.map((line, i) => lerpBuffers(line, b[i], t)),
      ),
    extentAt: (frame, layer) => between(frame, (f) => extents(f)[layer], lerpExtent),
    field: (frame, layer, ext, res) => {
      const f = exact(frame);
      const key = `run|${f}|${layer}|${res}|${ext.cx.toFixed(2)}|${ext.cy.toFixed(2)}|${ext.half.toFixed(2)}`;
      return cachedField(key, () => probabilityField(net(f), layer, ext, res));
    },
    wrongAt: (frame) =>
      memo(wrongCache, frame, (k) => {
        const layers = reps(k);
        return wrongPredictions(net(k), layers[layers.length - 1], labels);
      }),
    verdictAt: (frame) => between(frame, verdicts, lerpBuffers),
    verdictGridAt: (frame) =>
      between(
        frame,
        verdictGrids,
        (a, b, t) => a.map((line, i) => lerpBuffers(line, b[i], t)),
      ),
    verdictExtentAt: (frame) => between(frame, verdictExtents, lerpExtent),
    depthNet: (index) => depthNets[index],
    depthField: (index, res) =>
      cachedField(`depth|${index}|${res}`, () => probabilityField(depthNets[index], 0, inputExtent, res)),
  };
}
