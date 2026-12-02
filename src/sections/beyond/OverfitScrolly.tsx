/**
 * Pinned walkthrough of why more layers can hurt: the classes overlap -> the network learns the pattern
 * -> keeps going and memorizes the points -> what that did to the representation h3.
 */
import { useMemo, type ReactNode } from "react";
import { Plane2D } from "../../components/Plane2D";
import { Stat } from "../../components/Controls";
import { Scrolly } from "../../components/Scrolly";
import { TrainValChart } from "../../components/TrainValChart";
import { clamp } from "../../lib/geometry";
import { VERDICT_LINE, type MessyModel } from "../../lib/messy";
import { COLORS } from "../../lib/theme";
import { Meme } from "./Meme";
import { axisOverlay, ClassKey, FIELD_RES, intoVerdict, pct, unseenWrong, verdictOverlay } from "./shared";

const OVERLAP_STEP = 0;
const LEARN_STEP = 1;
const MEMORIZE_STEP = 2;
const H3_STEP = 3;
/** One meme per step, shown under the step's text. Drop the files into public/memes/. */
const STEP_MEMES: readonly string[] = ["meme-5.jpg", "meme-7.jpg", "meme-8.jpg", "meme-9.jpg"];
/** Within-step progress, leaving a little dead zone at both ends of each step. */
const progress = (t: number, step: number) => clamp((t - step - 0.1) / 0.8, 0, 1);
const countOnes = (mask: Uint8Array) => mask.reduce((a, b) => a + b, 0);

function useSteps(model: MessyModel): ReactNode[] {
  const frames = model.frames;
  const best = frames[model.bestFrame];
  const final = frames[frames.length - 1];
  return [
    <>
      <h3>First clue: the classes overlap</h3>
      <p>
        The <span style={{ color: COLORS.wrong }}>ringed</span> tumors sit among mostly the other class:{" "}
        <b>{countOnes(model.contested)}</b> of {model.labels.length}. The same check on the moons finds none.
      </p>
      <p>
        A network is a function: two tumors with the same measurements land on the same spot in <em>every</em> layer. No
        number of layers can pull them apart. Here, <b>some mistakes are the right answer.</b>
      </p>
    </>,
    <>
      <h3>Early on, it learns the pattern</h3>
      <p>
        The boundary bends gently and settles in the middle of the overlap. At step <b>{best.step}</b> it's right about{" "}
        <b style={{ color: COLORS.layers[2] }}>{pct(best.valAcc)}</b> of the unseen tumors: its best score of the whole run.
      </p>
      <p>
        It still gets {pct(1 - best.trainAcc)} of its own training tumors wrong. That's fine: in the overlap, being wrong
        about a few is the best you can do.
      </p>
    </>,
    <>
      <h3>Then it memorizes the points</h3>
      <p>
        The network doesn't know which points are just unlucky. It only knows they're wrong, so it spends its spare layers bending space to
        fix them, carving little pockets around single training tumors.
      </p>
      <p>
        Training accuracy climbs to <b>{pct(final.trainAcc)}</b>. Accuracy on unseen tumors falls to{" "}
        <b style={{ color: COLORS.wrong }}>{pct(final.valAcc)}</b>. <span style={{ color: COLORS.wrong }}>Red</span> rings
        are unseen tumors it now gets wrong.
      </p>
    </>,
    <>
      <h3>What it did to space</h3>
      <p>
        Follow the same points into <span className="l3">h₃</span>, where the final straight line decides. Every training
        dot ends up on its correct side. The line looks perfect.
      </p>
      <p>
        But look at the grid. To get there, the network folded space violently, and unseen tumors that sat near a
        memorized point got dragged along to the wrong side. The moons network bent gently because we built it to (see
        "Behind the scenes" in the recap). This one has no such brake, and this is what an unconstrained network does.{" "}
        <b>More layers made this folding possible. They did not make the answer better.</b>
      </p>
    </>,
  ];
}

export function OverfitScrolly({ model }: { model: MessyModel }) {
  const last = model.frames.length - 1;
  const best = model.bestFrame;
  const input = model.reps(0)[0];
  const steps = useSteps(model).map((step, i) => (
    <>
      {step}
      {STEP_MEMES[i] && <Meme image={STEP_MEMES[i]} alt="Meme" className="stepmeme" />}
    </>
  ));
  const overlay = useMemo(() => axisOverlay(model), [model]);

  const frameAt = (t: number, active: number) => {
    if (active === OVERLAP_STEP) return 0;
    if (active === LEARN_STEP) return progress(t, LEARN_STEP) * best;
    if (active === MEMORIZE_STEP) return best + progress(t, MEMORIZE_STEP) * (last - best);
    return last;
  };

  return (
    <Scrolly
      id="overfit-scrolly"
      steps={steps}
      graphic={(t, active) => {
        if (active === H3_STEP) {
          return <IntoH3 model={model} t={progress(t, H3_STEP)} />;
        }
        const frame = frameAt(t, active);
        const fi = Math.round(frame);
        const ext = model.inputExtent;
        const training = active >= LEARN_STEP;
        return (
          <div className="trainfig">
            <Plane2D
              positions={input}
              labels={model.labels}
              extent={ext}
              hollowMask={model.isVal}
              wrongMask={active === OVERLAP_STEP ? model.contested : active === MEMORIZE_STEP ? unseenWrong(model, fi) : null}
              field={
                training
                  ? { values: model.field(fi, 0, ext, FIELD_RES), res: FIELD_RES, extent: ext, contour: true, opacity: 0.9 }
                  : null
              }
              pointRadius={2.6}
              overlay={overlay}
              caption={<ClassKey model={model} />}
              ariaLabel="Mean nucleus radius against texture, coloured by diagnosis"
            />
            {training ? (
              <TrainValChart frames={model.frames} frame={frame} best={best} reveal height={150} />
            ) : (
              <div className="stats stats--center">
                <Stat label="tumors" value={model.labels.length} />
                <Stat label="in the overlap" value={countOnes(model.contested)} tone="bad" />
              </div>
            )}
          </div>
        );
      }}
    />
  );
}

function IntoH3({ model, t }: { model: MessyModel; t: number }) {
  const last = model.frames.length - 1;
  const view = intoVerdict(model, last, t);
  const wrong = useMemo(() => unseenWrong(model, last), [model, last]);
  const overlay = useMemo(() => verdictOverlay(model), [model]);
  const atEnd = t >= 0.98;
  const final = model.frames[last];
  return (
    <div className="trainfig">
      <Plane2D
        positions={view.positions}
        labels={model.labels}
        extent={view.extent}
        grid={view.grid}
        gridOpacity={0.5}
        hollowMask={model.isVal}
        wrongMask={wrong}
        line={atEnd ? { line: VERDICT_LINE, color: COLORS.layers[3], opacity: 0.95 } : null}
        pointRadius={2.6}
        overlay={atEnd ? overlay : undefined}
        caption={
          <span>
            {atEnd ? <b className="l3">h₃</b> : <b className="l0">x → h₃</b>} after {final.step} steps · training{" "}
            {pct(final.trainAcc)} · <span style={{ color: COLORS.wrong }}>unseen {pct(final.valAcc)}</span>
          </span>
        }
        ariaLabel="The same tumors inside the overfit network"
      />
      {atEnd && <p className="caption trainfig__note">h₃ rotated so the final line is vertical; distances log-compressed.</p>}
    </div>
  );
}
