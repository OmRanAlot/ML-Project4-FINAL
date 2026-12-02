/** Small pieces shared by the "Beyond the moons" visuals. */
import type { ReactNode } from "react";
import type { PlaneScales } from "../../components/Plane2D";
import { clamp, lerpBuffers, lerpExtent } from "../../lib/geometry";
import type { MessyModel } from "../../lib/messy";
import type { Extent } from "../../lib/types";

export const FIELD_RES = 72;

/** Axis names drawn inside the input-space plane. */
export function axisOverlay(model: MessyModel): (s: PlaneScales) => ReactNode {
  const [fx, fy] = model.data.meta.features;
  return (s) => (
    <g className="axislabels">
      <text x={s.width - 10} y={s.height - 10} textAnchor="end">
        {fx} →
      </text>
      <text x={10} y={18}>
        ↑ {fy}
      </text>
    </g>
  );
}

interface DepthView {
  positions: Float32Array;
  grid: Float32Array[];
  extent: Extent;
}

/**
 * Glide from the input space (t = 0) to the network's last space in verdict coordinates (t = 1).
 * Like the rest of the page, the glide is a visual blend: the network computes h3 in one go.
 */
export function intoVerdict(model: MessyModel, frame: number, t: number): DepthView {
  const s = clamp(t, 0, 1);
  const from = model.gridAt(frame, 0);
  const to = model.verdictGridAt(frame);
  return {
    positions: lerpBuffers(model.positionsAt(frame, 0), model.verdictAt(frame), s),
    grid: from.map((line, i) => lerpBuffers(line, to[i], s)),
    extent: lerpExtent(model.inputExtent, model.verdictExtentAt(frame), s),
  };
}

/** Axis names for the verdict view. */
export function verdictOverlay(model: MessyModel): (s: PlaneScales) => ReactNode {
  const [c0, c1] = model.data.meta.classNames;
  return (s) => (
    <g className="axislabels">
      <text x={10} y={s.height - 10}>
        ← {c0}
      </text>
      <text x={s.width - 10} y={s.height - 10} textAnchor="end">
        {c1} →
      </text>
    </g>
  );
}

/** Wrong predictions restricted to the held-out points. */
export function unseenWrong(model: MessyModel, frame: number): Uint8Array {
  return model.wrongAt(frame).map((w, i) => (model.isVal[i] ? w : 0));
}

export function ClassKey({ model }: { model: MessyModel }) {
  const [c0, c1] = model.data.meta.classNames;
  return (
    <span className="classkey">
      <span className="c0">● {c0}</span>
      <span className="c1">● {c1}</span>
      <span className="muted">● training · ○ unseen</span>
    </span>
  );
}

export const pct = (v: number): string => `${(v * 100).toFixed(0)}%`;
