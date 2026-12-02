/**
 * Training accuracy vs accuracy on held-out (validation) data over training.
 * The shaded wedge between them is the overfitting gap; the dashed marker is the
 * moment the network was best on data it never saw.
 */
import { useMemo } from "react";
import { area as d3area, line as d3line, scaleLinear } from "d3";
import { useElementSize } from "../hooks/useElementSize";
import { COLORS } from "../lib/theme";
import type { MessyFrame } from "../lib/messy";

export const TRAIN_COLOR = COLORS.ink;
export const VAL_COLOR = COLORS.layers[2];

interface Props {
  frames: MessyFrame[];
  frame: number;
  best: number;
  /** Draw curves only up to the current frame (for scroll-driven reveals). */
  reveal?: boolean;
  onScrub?: (f: number) => void;
  height?: number;
}

const M = { top: 16, right: 16, bottom: 28, left: 40 };
const Y_DOMAIN: [number, number] = [0.55, 1];
const TICK_COUNT = 5;

export function TrainValChart({ frames, frame, best, reveal = false, onScrub, height = 180 }: Props) {
  const { ref, width } = useElementSize<HTMLDivElement>();
  const w = Math.max(0, width);
  const last = frames.length - 1;
  const x = useMemo(() => scaleLinear().domain([0, last]).range([M.left, w - M.right]), [last, w]);
  const y = useMemo(() => scaleLinear().domain(Y_DOMAIN).range([height - M.bottom, M.top]).clamp(true), [height]);

  const upTo = reveal ? Math.max(1, Math.ceil(frame)) : last;
  const shown = useMemo(() => frames.slice(0, upTo + 1), [frames, upTo]);
  const trainPath = d3line<MessyFrame>().x((_, i) => x(i)).y((f) => y(f.trainAcc))(shown) ?? "";
  const valPath = d3line<MessyFrame>().x((_, i) => x(i)).y((f) => y(f.valAcc))(shown) ?? "";
  const gapPath =
    d3area<MessyFrame>()
      .x((_, i) => x(i))
      .y0((f) => y(f.valAcc))
      .y1((f) => y(Math.max(f.trainAcc, f.valAcc)))(shown) ?? "";

  const fi = Math.min(last, Math.max(0, Math.round(frame)));
  const current = frames[fi];
  const ticks = Array.from({ length: TICK_COUNT }, (_, i) => Math.round((i / (TICK_COUNT - 1)) * last));
  const showBest = !reveal || frame >= best;

  const handlePointer = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!onScrub || (e.type === "pointermove" && e.buttons !== 1)) return;
    const rect = e.currentTarget.getBoundingClientRect();
    onScrub(Math.max(0, Math.min(last, x.invert(e.clientX - rect.left))));
  };

  return (
    <div className="metrics trainval" ref={ref}>
      {w > 0 && (
        <svg
          width={w}
          height={height}
          onPointerDown={handlePointer}
          onPointerMove={handlePointer}
          style={{ cursor: onScrub ? "ew-resize" : "default", touchAction: "pan-y" }}
          role="img"
          aria-label={`Accuracy on training data versus unseen data over training. At step ${current.step}: training ${(current.trainAcc * 100).toFixed(1)}%, unseen ${(current.valAcc * 100).toFixed(1)}%.`}
        >
          {[0.6, 0.7, 0.8, 0.9, 1].map((t) => (
            <g key={t}>
              <line x1={M.left} x2={w - M.right} y1={y(t)} y2={y(t)} stroke={COLORS.faint} />
              <text x={M.left - 6} y={y(t)} dy="0.32em" textAnchor="end" className="metrics__tick">
                {Math.round(t * 100)}%
              </text>
            </g>
          ))}
          {ticks.map((i) => (
            <text key={i} x={x(i)} y={height - 8} textAnchor="middle" className="metrics__tick">
              {frames[i].step}
            </text>
          ))}
          <path d={gapPath} fill={COLORS.wrong} opacity={0.18} />
          {showBest && (
            <g>
              <line
                x1={x(best)}
                x2={x(best)}
                y1={M.top - 6}
                y2={height - M.bottom}
                stroke={VAL_COLOR}
                strokeDasharray="4 4"
                opacity={0.7}
              />
              <text x={x(best) + 5} y={M.top + 2} className="metrics__tick trainval__best">
                best on unseen data
              </text>
            </g>
          )}
          <path d={trainPath} fill="none" stroke={TRAIN_COLOR} strokeWidth={2} />
          <path d={valPath} fill="none" stroke={VAL_COLOR} strokeWidth={2.4} />
          <line x1={x(frame)} x2={x(frame)} y1={M.top - 4} y2={height - M.bottom} stroke="#fff" strokeOpacity={0.5} />
          <circle cx={x(frame)} cy={y(current.trainAcc)} r={4} fill={TRAIN_COLOR} />
          <circle cx={x(frame)} cy={y(current.valAcc)} r={4} fill={VAL_COLOR} />
        </svg>
      )}
      <div className="trainval__legend">
        <span>
          <i style={{ background: TRAIN_COLOR }} /> training data
        </span>
        <span>
          <i style={{ background: VAL_COLOR }} /> unseen data
        </span>
        <span>
          <i className="trainval__gapswatch" /> the gap
        </span>
        <span className="trainval__axis">training step →</span>
      </div>
    </div>
  );
}
