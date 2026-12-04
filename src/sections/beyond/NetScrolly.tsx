/**
 * One experiment as a pinned scrolly: the plot stays on the left while scrolling swaps in the
 * next network, and the card on the right shows its scores. A step can hold several networks to compare.
 */
import { memo, useMemo } from "react";
import { PlayScrubber } from "../../components/Controls";
import { Plane2D } from "../../components/Plane2D";
import { Scrolly } from "../../components/Scrolly";
import { usePlayback } from "../../hooks/usePlayback";
import { clamp } from "../../lib/geometry";
import { compilePath, planeAt } from "../../lib/plane";
import { fieldOf, linesOf, pct, type ShapeResult, type ShapesData } from "../../lib/shapes";
import { NetGlyph } from "./NetGlyph";
import { RunDots } from "./RunDots";

/** Where the first run has no boundary, plot the best run instead. Set to false to plot the first run anyway. */
const SHOW_LEARNED_RUN = true;

const learnedOf = (r: ShapeResult) => (SHOW_LEARNED_RUN ? r.learned : undefined);

/** Shorter than the default: there are many networks and each needs only a glance. */
const VH_PER_NET = 65;

/** The plane slider runs 0..100 whatever the number of layers, so it keeps its place between networks. */
const PLANE_STOPS = 101;
const PLANE_PER_SECOND = 25;
const FADE_LAYERS = 0.25;
/** How close to a whole layer (in layers) still counts as being at it. */
const SETTLED = 0.04;
const GRID_OPACITY = 0.8;

interface NetProps {
  data: ShapesData;
  result: ShapeResult;
  title: string;
}

function speedNote(result: ShapeResult, data: ShapesData): string {
  const { seeds, reachAcc } = data.meta;
  const target = `${Math.round(reachAcc * 100)}%`;
  if (result.reachedStep === null) return `never reached ${target} training`;
  const runs = result.reachedRuns === seeds ? "" : ` (${result.reachedRuns} of ${seeds} runs)`;
  return `${target} training by step ${result.reachedStep}${runs}`;
}

interface NetPlotProps extends NetProps {
  /** 0 = the original plane, 1 = after the last layer. */
  progress: number;
}

function planeLabel(depth: number, layers: number): string {
  const nearest = Math.round(depth);
  const isSettled = Math.abs(depth - nearest) < SETTLED;
  if (isSettled && nearest === 0) return "original plane";
  if (isSettled && nearest === layers) return `after ${layers === 1 ? "the layer" : `all ${layers} layers`}`;
  return isSettled ? `after layer ${nearest}` : `inside layer ${Math.ceil(depth)}`;
}

const zoomLabel = (zoomOut: number): string =>
  zoomOut < 1.05 ? "" : ` · zoomed out ${zoomOut < 10 ? zoomOut.toFixed(1) : Math.round(zoomOut)}×`;

/** Memoized so scrolling within a step doesn't redraw the canvas. */
const NetPlot = memo(function NetPlot({ data, result, title, progress }: NetPlotProps) {
  const { meta } = data;
  const shown = learnedOf(result) ?? result;
  const layers = useMemo(() => compilePath(shown, meta.extent, meta.gridSamples), [shown, meta]);
  const field = useMemo(() => fieldOf(shown.field), [shown]);
  const lines = useMemo(() => linesOf(shown.boundary), [shown]);
  const view = useMemo(() => planeAt(layers, progress), [layers, progress]);
  const depthLeft = result.widths.length - view.depth;
  // The boundary belongs to the original plane, and the straight line to the last one.
  const boundary = clamp(1 - view.depth / FADE_LAYERS, 0, 1);
  const line = clamp(1 - depthLeft / FADE_LAYERS, 0, 1);
  const [a, b, c] = shown.head;
  return (
    <Plane2D
      positions={view.points}
      labels={data.data.y}
      extent={view.extent}
      grid={view.grid}
      gridOpacity={GRID_OPACITY}
      field={boundary > 0 ? { values: field, res: meta.fieldRes, extent: meta.extent, contour: true, lines, opacity: 0.9 * boundary } : null}
      line={line > 0 ? { line: { a, b, c }, opacity: line } : null}
      caption={`${title} · ${planeLabel(view.depth, result.widths.length)}${zoomLabel(view.zoomOut)}`}
      ariaLabel={`${title}: ${planeLabel(view.depth, result.widths.length)}`}
    />
  );
});

function NetStats({ data, result, title }: NetProps) {
  const learned = learnedOf(result);
  return (
    <div className="netstats">
      <h3>{title}</h3>
      <NetGlyph widths={result.widths} />
      <dl className="netstats__nums">
        <div>
          <dt>training</dt>
          <dd>{pct(result.trainAcc)}</dd>
        </div>
        <div>
          <dt>unseen</dt>
          <dd>{pct(result.testAcc)}</dd>
        </div>
      </dl>
      <RunDots accs={result.testAccs} />
      <p className="netstats__note">
        {result.params.toLocaleString("en-US")} numbers to learn
        <br />
        {speedNote(result, data)}
      </p>
      {learned && (
        <p className="netstats__note netstats__note--learned">
          The plot shows run {learned.run} of {data.meta.seeds}, the best one: {pct(learned.trainAcc)} training,{" "}
          {pct(learned.testAcc)} unseen. The numbers above average all {data.meta.seeds} runs.
        </p>
      )}
    </div>
  );
}

interface NetScrollyProps {
  data: ShapesData;
  results: readonly ShapeResult[];
  titleOf: (result: ShapeResult) => string;
  /** How many networks each step shows side by side. */
  perStep?: number;
}

export function NetScrolly({ data, results, titleOf, perStep = 1 }: NetScrollyProps) {
  const playback = usePlayback(PLANE_STOPS, PLANE_PER_SECOND, 0);
  const progress = playback.frame / (PLANE_STOPS - 1);
  const groups = useMemo(
    () =>
      Array.from({ length: Math.ceil(results.length / perStep) }, (_, i) =>
        results.slice(i * perStep, (i + 1) * perStep),
      ),
    [results, perStep],
  );
  const steps = groups.map((group) => (
    <div className="netstats-group">
      {group.map((r) => (
        <NetStats key={r.widths.join("-")} data={data} result={r} title={titleOf(r)} />
      ))}
    </div>
  ));
  return (
    <Scrolly
      steps={steps}
      vhPerStep={VH_PER_NET}
      graphic={(_, active) => (
        <div className={`netfig ${perStep > 1 ? "netfig--multi" : ""}`}>
          <div className="netfig__plots" style={{ ["--cols" as string]: perStep }}>
            {groups[active].map((r, i) => (
              <NetPlot key={i} data={data} result={r} title={titleOf(r)} progress={progress} />
            ))}
          </div>
          <PlayScrubber
            subject="plane shift"
            frame={playback.frame}
            count={PLANE_STOPS}
            playing={playback.playing}
            onToggle={playback.toggle}
            onScrub={playback.scrub}
            label="shift the plane"
          />
        </div>
      )}
    />
  );
}
