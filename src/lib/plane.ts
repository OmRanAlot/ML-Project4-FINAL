/** Section 09: the plane partway through a network, blended between the exported layers. */
import { clamp, extentOf, lerpBuffers, lerpExtent } from "./geometry";
import type { PlanePath } from "./shapes";
import type { Extent } from "./types";

interface CompiledLayer {
  points: Float32Array;
  grid: Float32Array[];
  extent: Extent;
}

export interface PlaneView extends CompiledLayer {
  /** The fractional layer actually shown: 0 is the input. */
  depth: number;
  /** How many times wider this view is than the input view. */
  zoomOut: number;
}

function splitLines(flat: readonly number[], samples: number): Float32Array[] {
  const size = 2 * samples;
  return Array.from({ length: Math.floor(flat.length / size) }, (_, i) =>
    Float32Array.from(flat.slice(i * size, (i + 1) * size)),
  );
}

export function compilePath(path: PlanePath, inputExtent: Extent, gridSamples: number): CompiledLayer[] {
  return path.layers.map((layer, k) => {
    const points = Float32Array.from(layer.points);
    const fitted = extentOf([points]);
    // Never zoom in past the input view, so a plane that shrinks looks like it shrinks.
    const extent = k === 0 ? inputExtent : { ...fitted, half: Math.max(fitted.half, inputExtent.half) };
    return { points, grid: splitLines(layer.grid, gridSamples), extent };
  });
}

/** `progress` runs from 0 (input) to 1 (after the last layer). */
export function planeAt(layers: readonly CompiledLayer[], progress: number): PlaneView {
  const last = layers.length - 1;
  const depth = clamp(progress, 0, 1) * last;
  const k = Math.min(Math.floor(depth), last - 1);
  const t = depth - k;
  const [from, to] = [layers[k], layers[k + 1]];
  const extent = lerpExtent(from.extent, to.extent, t);
  return {
    depth,
    points: lerpBuffers(from.points, to.points, t),
    grid: from.grid.map((line, i) => lerpBuffers(line, to.grid[i], t)),
    extent,
    zoomOut: extent.half / layers[0].extent.half,
  };
}
