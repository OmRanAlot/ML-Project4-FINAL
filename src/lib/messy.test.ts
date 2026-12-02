import { describe, expect, test } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { compileNet, forwardAll, HIDDEN } from "./mlp";
import {
  bestFrameIndex,
  contestedMask,
  createMessyModel,
  gridLines,
  headLine,
  isMessyData,
  probabilityField,
  toVerdictSpace,
  wrongPredictions,
} from "./messy";
import type { NetParams } from "./types";

/** A network whose blocks all output zero, so the head alone decides: class 1 iff b > 0. */
function constantNet(b: number): NetParams {
  const block = {
    W1: Array.from({ length: HIDDEN }, () => [0, 0]),
    b1: Array.from({ length: HIDDEN }, () => 0),
    W2: [Array.from({ length: HIDDEN }, () => 0), Array.from({ length: HIDDEN }, () => 0)],
    b2: [0, 0],
  };
  return { blocks: [block], head: { w: [1, 0], b } };
}

describe("bestFrameIndex", () => {
  test("returns the earliest frame with the highest validation accuracy", () => {
    expect(bestFrameIndex([{ valAcc: 0.5 }, { valAcc: 0.9 }, { valAcc: 0.9 }, { valAcc: 0.8 }])).toBe(1);
  });
});

describe("contestedMask", () => {
  test("flags a point surrounded by the other class and nothing in clean clusters", () => {
    // Two tight clusters; point 6 is a class-1 point sitting inside the class-0 cluster.
    const pts = Float32Array.from([0, 0, 0.1, 0, 0, 0.1, 5, 5, 5.1, 5, 5, 5.1, 0.05, 0.05]);
    const labels = [0, 0, 0, 1, 1, 1, 1];
    const mask = contestedMask(pts, labels, 3);
    expect(Array.from(mask)).toEqual([0, 0, 0, 0, 0, 0, 1]);
  });
});

describe("network helpers", () => {
  test("wrongPredictions compares the head's decision with each label", () => {
    const net = compileNet(constantNet(1), true); // always predicts class 1
    const last = Float32Array.from([0, 0, 0, 0, 0, 0]);
    expect(Array.from(wrongPredictions(net, last, [1, 0, 1]))).toEqual([0, 1, 0]);
  });

  test("probabilityField is constant for a constant network and lies in (0, 1)", () => {
    const net = compileNet(constantNet(2), true);
    const field = probabilityField(net, 0, { cx: 0, cy: 0, half: 1 }, 4);
    expect(field).toHaveLength(16);
    field.forEach((p) => expect(p).toBeCloseTo(1 / (1 + Math.exp(-2)), 5));
  });

  test("headLine is the zero set of the final logistic head", () => {
    const net = compileNet({ ...constantNet(0.5), head: { w: [2, -1], b: 0.5 } }, true);
    expect(headLine(net)).toEqual({ a: 2, b: -1, c: 0.5 });
  });
});

describe("toVerdictSpace", () => {
  test("puts the final line on x = 0 and keeps every point on its side", () => {
    // Head: 3x + 4y - 5 = 0 (norm 5). Points: on the line, positive side, negative side.
    const net = compileNet({ ...constantNet(0), head: { w: [3, 4], b: -5 } }, true);
    const pts = Float32Array.from([3, -1, 10, 10, -10, -10]);
    const v = toVerdictSpace(net, pts);
    expect(v[0]).toBeCloseTo(0, 6);
    expect(v[2]).toBeGreaterThan(0);
    expect(v[4]).toBeLessThan(0);
    // asinh of the signed distance: (3*10 + 4*10 - 5) / 5 = 13
    expect(v[2]).toBeCloseTo(Math.asinh(13), 5);
  });
});

describe("gridLines", () => {
  test("covers the extent with vertical and horizontal lines on the spacing", () => {
    const lines = gridLines({ cx: 0, cy: 0, half: 1 }, 0.5, 5);
    expect(lines).toHaveLength(10); // 5 vertical (-1..1) + 5 horizontal
    expect(Array.from(lines[0].filter((_, i) => i % 2 === 0))).toEqual([-1, -1, -1, -1, -1]);
    const lastLine = lines[9];
    expect(Array.from(lastLine.filter((_, i) => i % 2 === 1))).toEqual([1, 1, 1, 1, 1]);
  });
});

const dataPath = resolve(__dirname, "../../public/data/messy.json");

describe.runIf(existsSync(dataPath))("exported messy.json", () => {
  const json: unknown = JSON.parse(readFileSync(dataPath, "utf8"));

  test("has the expected shape", () => {
    expect(isMessyData(json)).toBe(true);
    expect(isMessyData({ data: {} })).toBe(false);
  });

  test("browser predictions reproduce the exported train and validation accuracy", () => {
    if (!isMessyData(json)) throw new Error("bad file");
    const model = createMessyModel(json);
    for (const f of [0, model.bestFrame, model.frames.length - 1]) {
      const wrong = model.wrongAt(f);
      let trainWrong = 0;
      let valWrong = 0;
      wrong.forEach((w, i) => {
        if (model.isVal[i]) valWrong += w;
        else trainWrong += w;
      });
      const nVal = model.labels.length - model.nTrain;
      expect(1 - trainWrong / model.nTrain).toBeCloseTo(model.frames[f].trainAcc, 2);
      expect(1 - valWrong / nVal).toBeCloseTo(model.frames[f].valAcc, 2);
    }
  });

  test("the run overfits: training ends perfect while validation falls below its peak", () => {
    if (!isMessyData(json)) throw new Error("bad file");
    const model = createMessyModel(json);
    const final = model.frames[model.frames.length - 1];
    expect(final.trainAcc).toBe(1);
    expect(model.frames[model.bestFrame].valAcc - final.valAcc).toBeGreaterThan(0.03);
  });

  test("depth networks run end to end with the right number of blocks", () => {
    if (!isMessyData(json)) throw new Error("bad file");
    const model = createMessyModel(json);
    json.depth.forEach((d, i) => {
      expect(model.depthNet(i).blocks).toHaveLength(d.blocks);
      expect(forwardAll(model.depthNet(i), Float32Array.from([0, 0]))).toHaveLength(d.blocks + 1);
    });
  });
});
