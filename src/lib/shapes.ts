/** Section 09's results (public/data/shapes.json, written by training/train_shapes.py). */
import type { Extent } from "./types";

/** One space: flat [x, y, x, y, ...] lists of the training points and the grid lines. */
export interface PlaneLayer {
  points: number[];
  grid: number[];
}

/** What the plane looks like at the input and after every block, and the final line [a, b, c]. */
export interface PlanePath {
  layers: PlaneLayer[];
  head: number[];
}

export interface ShapeResult extends PlanePath {
  /** Neurons in each block, first to last. */
  widths: number[];
  params: number;
  /** Averages over every run. */
  trainAcc: number;
  testAcc: number;
  /** Unseen accuracy of each run; the first run is the plotted one. */
  testAccs: number[];
  /** How many runs reached meta.reachAcc on the training points, and the median step among them. */
  reachedRuns: number;
  reachedStep: number | null;
  shownTrainAcc: number;
  shownTestAcc: number;
  /** p(class 1) in percent, row 0 = top. Coarse: for shading only. */
  field: number[];
  /** The p = 0.5 boundary traced finely, as flat [x, y, x, y, ...] polylines in plot coordinates. */
  boundary: number[][];
  /** Only when the first run answers the same everywhere (no boundary): the best run instead. */
  learned?: PlanePath & { run: number; trainAcc: number; testAcc: number; field: number[]; boundary: number[][] };
}

export interface ShapesData {
  meta: {
    steps: number;
    learningRate: number;
    seeds: number;
    reachAcc: number;
    nTrain: number;
    nTest: number;
    features: [string, string];
    classNames: [string, string];
    fieldRes: number;
    /** Points along each grid line. */
    gridSamples: number;
    extent: Extent;
  };
  data: { x: number[][]; y: number[] };
  line: { trainAcc: number; testAcc: number; field: number[] };
  depth: ShapeResult[];
  width: ShapeResult[];
  shapes: ShapeResult[];
}

function isPath(p: PlanePath, depth: number, points: number): boolean {
  return (
    p.head?.length === 3 &&
    Array.isArray(p.layers) &&
    p.layers.length === depth + 1 &&
    p.layers.every((l) => l?.points?.length === 2 * points && l.grid?.length > 0 && l.grid.length === p.layers[0].grid.length)
  );
}

const isLines = (lines: unknown): boolean =>
  Array.isArray(lines) && lines.every((l) => Array.isArray(l) && l.length >= 4 && l.length % 2 === 0);

function isResult(r: ShapeResult, cells: number, points: number): boolean {
  return (
    Array.isArray(r?.widths) &&
    Array.isArray(r.testAccs) &&
    r.field?.length === cells &&
    isLines(r.boundary) &&
    isPath(r, r.widths.length, points) &&
    (r.learned === undefined ||
      (r.learned.field?.length === cells && isLines(r.learned.boundary) && isPath(r.learned, r.widths.length, points)))
  );
}

export function isShapesData(value: unknown): value is ShapesData {
  const v = value as ShapesData | null;
  if (!v?.meta?.extent || !(v.meta.gridSamples > 1) || v.meta.features?.length !== 2 || v.meta.classNames?.length !== 2) return false;
  if ( !Array.isArray(v.data?.x) || v.data.x.length !== v.data.y?.length) return false;
  const cells = v.meta.fieldRes ** 2;
  if (v.line?.field?.length !== cells) return false;
  return [v.depth, v.width, v.shapes].every(
    (group) => Array.isArray(group) && group.length > 0 && group.every((r) => isResult(r, cells, v.data.x.length)),
  );
}

/** Rounded down, so 99.95% never reads as a perfect 100%. */
export const pct = (v: number): string => `${(Math.floor(v * 1000 + 1e-6) / 10).toFixed(1)}%`;

export const shapeName = (widths: readonly number[]): string => widths.join(" → ");

/** Probability field in [0, 1] for Plane2D. */
export const fieldOf = (percent: readonly number[]): Float32Array => Float32Array.from(percent, (p) => p / 100);

/** Boundary polylines for Plane2D. */
export const linesOf = (lines: readonly (readonly number[])[]): Float32Array[] => lines.map((l) => Float32Array.from(l));
