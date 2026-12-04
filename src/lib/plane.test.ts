import { describe, expect, test } from "vitest";
import { compilePath, planeAt } from "./plane";

const extent = { cx: 0, cy: 0, half: 2 };
const path = {
  head: [1, 0, 0],
  layers: [
    { points: [-1, 0, 1, 0], grid: [-2, 0, 2, 0, 0, -2, 0, 2] },
    { points: [-10, 0, 10, 0], grid: [-20, 0, 20, 0, 0, -20, 0, 20] },
    { points: [3, 3, 3, 3], grid: [3, 3, 3, 3, 3, 3, 3, 3] },
  ],
};
const layers = compilePath(path, extent, 2);

describe("planeAt", () => {
  test("starts at the untouched input plane", () => {
    const view = planeAt(layers, 0);
    expect(Array.from(view.points)).toEqual(path.layers[0].points);
    expect(view.grid).toHaveLength(2);
    expect(view.extent).toEqual(extent);
    expect(view.zoomOut).toBe(1);
  });

  test("blends neighboring layers and zooms out to fit", () => {
    expect(planeAt(layers, 0.25).points[0]).toBeCloseTo(-5.5);
    expect(planeAt(layers, 0.5).zoomOut).toBeGreaterThan(5);
  });

  test("ends at the last layer without zooming in on a collapsed plane", () => {
    const view = planeAt(layers, 1);
    expect(Array.from(view.points)).toEqual([3, 3, 3, 3]);
    expect(view.extent.half).toBe(2);
  });
});
