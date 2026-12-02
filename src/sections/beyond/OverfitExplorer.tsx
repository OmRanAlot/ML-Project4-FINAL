/** Scrub through the overfitting run: the boundary in input space next to the same moment in h3. */
import { useMemo, useState } from "react";
import { Plane2D } from "../../components/Plane2D";
import { PlayScrubber, Toggle } from "../../components/Controls";
import { TrainValChart, VAL_COLOR } from "../../components/TrainValChart";
import { usePlayback } from "../../hooks/usePlayback";
import { VERDICT_LINE, type MessyModel } from "../../lib/messy";
import { COLORS } from "../../lib/theme";
import { axisOverlay, ClassKey, FIELD_RES, pct, unseenWrong, verdictOverlay } from "./shared";

const PLAY_FPS = 9;
const EMPTY = new Uint8Array(0);

export function OverfitExplorer({ model }: { model: MessyModel }) {
  const frames = model.frames;
  const last = frames.length - 1;
  const playback = usePlayback(frames.length, PLAY_FPS, last);
  const [showUnseen, setShowUnseen] = useState(true);
  const [showGrid, setShowGrid] = useState(true);
  const overlay = useMemo(() => axisOverlay(model), [model]);

  const fi = Math.round(playback.frame);
  const current = frames[fi];
  const n = showUnseen ? model.labels.length : model.nTrain;
  const labels = useMemo(() => model.labels.slice(0, n), [model.labels, n]);
  const wrong = useMemo(() => unseenWrong(model, fi), [model, fi]);
  const verdictLabels = useMemo(() => verdictOverlay(model), [model]);

  const visible = (buf: Float32Array) => (showUnseen ? buf : buf.subarray(0, 2 * model.nTrain));
  const inputExt = model.inputExtent;

  return (
    <div className="explorer">
      <div className="prose">
        <h3>Scrub through it yourself</h3>
        <p>
          Left: the network's decision in the original measurements. Right: the same moment inside the network, in{" "}
          <span className="l3">h₃</span>. Press play and watch the pockets appear on the left while the grid on the right
          folds harder and the gap in the chart opens up. Drag on the chart to jump to any moment.
        </p>
      </div>
      <div className="beyond__pair">
        <Plane2D
          positions={visible(model.positionsAt(playback.frame, 0))}
          labels={labels}
          extent={inputExt}
          field={{ values: model.field(fi, 0, inputExt, FIELD_RES), res: FIELD_RES, extent: inputExt, contour: true, opacity: 0.9 }}
          hollowMask={showUnseen ? model.isVal : EMPTY}
          wrongMask={showUnseen ? wrong : null}
          pointRadius={2.4}
          overlay={overlay}
          caption={<ClassKey model={model} />}
          ariaLabel="Decision boundary in the original measurements"
        />
        <Plane2D
          positions={visible(model.verdictAt(playback.frame))}
          labels={labels}
          extent={model.verdictExtentAt(playback.frame)}
          grid={showGrid ? model.verdictGridAt(playback.frame) : undefined}
          gridOpacity={0.5}
          line={{ line: VERDICT_LINE, color: COLORS.layers[3], opacity: 0.95 }}
          overlay={verdictLabels}
          hollowMask={showUnseen ? model.isVal : EMPTY}
          wrongMask={showUnseen ? wrong : null}
          pointRadius={2.4}
          caption={
            <span>
              <b className="l3">h₃</b>, rotated so the final line is vertical, distances log-compressed
            </span>
          }
          ariaLabel="The same points in the network's last representation"
        />
      </div>
      <div className="beyond__controls">
        <PlayScrubber
          frame={playback.frame}
          count={frames.length}
          playing={playback.playing}
          onToggle={playback.toggle}
          onScrub={playback.scrub}
          label={
            <>
              step <b>{current.step}</b> · train {pct(current.trainAcc)} ·{" "}
              <span style={{ color: VAL_COLOR }}>unseen {pct(current.valAcc)}</span>
            </>
          }
        />
        <TrainValChart frames={frames} frame={playback.frame} best={model.bestFrame} onScrub={playback.scrub} />
        <div className="toggles">
          <Toggle checked={showUnseen} onChange={setShowUnseen}>
            unseen tumors
          </Toggle>
          <Toggle checked={showGrid} onChange={setShowGrid}>
            warped grid
          </Toggle>
          <button className="btn" onClick={() => playback.scrub(model.bestFrame)}>
            jump to the best moment
          </button>
        </div>
      </div>
    </div>
  );
}
