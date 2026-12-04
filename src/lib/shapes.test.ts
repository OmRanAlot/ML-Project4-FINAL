import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fieldOf, isShapesData, linesOf, pct, shapeName } from "./shapes";

const json: unknown = JSON.parse(readFileSync(resolve(__dirname, "../../public/data/shapes.json"), "utf8"));

describe("formatting", () => {
  test("never rounds an imperfect score up to 100%", () => {
    expect(pct(0.9995)).toBe("99.9%");
    expect(pct(0.8675)).toBe("86.7%");
    expect(pct(1)).toBe("100.0%");
  });

  test("names a shape and scales a percent field", () => {
    expect(shapeName([128, 256, 2048])).toBe("128 → 256 → 2048");
    expect(Array.from(fieldOf([0, 50, 100]))).toEqual([0, 0.5, 1]);
    expect(linesOf([[0, 1, 2, 3]]).map((l) => Array.from(l))).toEqual([[0, 1, 2, 3]]);
  });
});

describe("exported shapes.json", () => {
  test("has the expected shape and rejects other values", () => {
    expect(isShapesData(json)).toBe(true);
    expect(isShapesData({ data: {} })).toBe(false);
    expect(isShapesData(null)).toBe(false);
  });

  test("rejects a boundary polyline with a dangling coordinate", () => {
    if (!isShapesData(json)) throw new Error("bad file");
    const [first, ...rest] = json.shapes;
    const broken = { ...json, shapes: [{ ...first, boundary: [[0, 1, 2]] }, ...rest] };
    expect(isShapesData(broken)).toBe(false);
  });

  test("every plotted network that draws a boundary exports one", () => {
    if (!isShapesData(json)) throw new Error("bad file");
    for (const r of [...json.depth, ...json.width, ...json.shapes]) {
      const shown = r.learned ?? r;
      const hasBoundary = Math.min(...shown.field) < 50 && Math.max(...shown.field) > 50;
      if (hasBoundary) expect(shown.boundary.length).toBeGreaterThan(0);
    }
  });

  test("covers every requested neuron count at three layers", () => {
    if (!isShapesData(json)) throw new Error("bad file");
    expect(json.width.map((r) => r.widths)).toEqual([1, 4, 16, 64, 128, 256, 512, 2048, 10000].map((w) => [w, w, w]));
  });

  test("includes the requested tapers, each next to its mirror image", () => {
    if (!isShapesData(json)) throw new Error("bad file");
    const names = json.shapes.map((r) => shapeName(r.widths));
    expect(names).toContain("128 → 256 → 2048");
    expect(names).toContain("512 → 256 → 128");
    for (let i = 0; i < json.shapes.length; i += 2) {
      expect(json.shapes[i + 1].widths).toEqual([...json.shapes[i].widths].reverse());
      expect(json.shapes[i + 1].params).toBe(json.shapes[i].params);
    }
  });

  test("the exported final line reproduces the plotted training accuracy", () => {
    if (!isShapesData(json)) throw new Error("bad file");
    const { x, y } = json.data;
    for (const r of [...json.depth, ...json.width, ...json.shapes]) {
      const last = r.layers[r.layers.length - 1].points;
      const right = y.filter(
        (label, i) => Number(r.head[0] * last[2 * i] + r.head[1] * last[2 * i + 1] + r.head[2] > 0) === label,
      ).length;
      expect(Math.abs(right / x.length - r.shownTrainAcc)).toBeLessThanOrEqual(0.01);
    }
  });
});
