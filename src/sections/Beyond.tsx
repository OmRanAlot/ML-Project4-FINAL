/**
 * Epilogue after the recap: are more layers always better, and what happens on real data?
 * Shows the depth experiment first, then why depth can hurt (overfitting), then the answer.
 * Depth is the main question; the real tumor data is where we test it, since its classes overlap.
 */
import { useMemo } from "react";
import { Plane2D } from "../components/Plane2D";
import { useMessyData } from "../hooks/useMessyData";
import type { MessyModel } from "../lib/messy";
import { DepthCompare } from "./beyond/DepthCompare";
import { OverfitExplorer } from "./beyond/OverfitExplorer";
import { OverfitScrolly } from "./beyond/OverfitScrolly";
import { SegueDeck } from "./beyond/SegueDeck";
import { axisOverlay, ClassKey, pct } from "./beyond/shared";

/** The data and the train/unseen split, with the plot alongside. */
function DataIntro({ model }: { model: MessyModel }) {
  const { meta } = model.data;
  const [c0, c1] = meta.classNames;
  const overlay = useMemo(() => axisOverlay(model), [model]);
  return (
    <div className="dataintro beyond__depthhead">
      <div className="dataintro__plot">
        <Plane2D
          positions={model.reps(0)[0]}
          labels={model.labels}
          extent={model.inputExtent}
          hollowMask={model.isVal}
          pointRadius={2.6}
          overlay={overlay}
          caption={<ClassKey model={model} />}
          ariaLabel={`All ${model.labels.length} tumors: ${meta.features[0]} across, ${meta.features[1]} up, coloured by diagnosis`}
        />
      </div>
      <div className="dataintro__text prose">
        <h3>The data: real tumors</h3>
        <p>
          The {meta.dataset} dataset has <b>{model.labels.length}</b> breast tumors, each already diagnosed as{" "}
          <span className="c0">{c0} (not cancer, blue)</span> or <span className="c1">{c1} (cancer, amber)</span>. Doctors took
          a small sample of each tumor, and the cell nuclei in it were measured under a microscope.
        </p>
        <p>
          We use two of those measurements, so each tumor is one dot on a 2D plot, just like the moons:
        </p>
        <ul>
          <li>
            <b>Across: {meta.features[0]}.</b> The average size of that tumor's cell nuclei.
          </li>
          <li>
            <b>Up: {meta.features[1]}.</b> How uneven the shading of those nuclei is, on average.
          </li>
        </ul>
        <p>
          <b>The network's job:</b> given those two numbers, predict {c0} or {c1}.
        </p>

        <h3>The test: hide some tumors</h3>
        <p>
          Each network trains on only <b>{meta.nTrain}</b> tumors. The other <b>{meta.nVal}</b> are hidden from it, like new
          patients. That gives two scores: <b>training</b> accuracy, on tumors it studied, and <b>unseen</b> accuracy, on tumors
          it has never met. A network can score well on the first just by memorizing, so the second is the one that counts.
        </p>
        <p>
          The moon accuracies earlier on this page were all training scores. That's fine for watching a transformation, but
          it can't tell you whether a network will work on new data.
        </p>
      </div>
    </div>
  );
}

/** The setup of the depth comparison and how to read it. */
function ExperimentIntro({ model }: { model: MessyModel }) {
  const { meta, depth } = model.data;
  const maxBlocks = depth[depth.length - 1].blocks;
  return (
    <div className="prose beyond__depthhead">
      <h3>The experiment: change only the depth</h3>
      <p>
        We start with a plain straight line (no blocks), then train networks with {depth.map((d) => d.blocks).join(", ")}{" "}
        blocks. A block is the same unit as before: 2 numbers → {meta.hidden} → ReLU → 2 numbers. Every network gets the same
        training tumors and the same {meta.steps} training steps; only the number of blocks changes.
      </p>
      <p>
        <b>How to read it:</b> each plot is one model. The dots are the {meta.nTrain} training tumors. The background colour
        is what the model would predict at that spot, and the edge between the colours is its decision boundary. Going from
        no blocks to {maxBlocks}, watch the shape of that edge, then compare the two scores underneath.
      </p>
    </div>
  );
}

function DepthProse({ model }: { model: MessyModel }) {
  const { depth, meta } = model.data;
  const shallow = depth[0];
  const memorizers = depth.filter((d) => d.blocks > 1 && d.trainAcc >= 0.999);
  const deepVal = memorizers.length ? Math.min(...memorizers.map((d) => d.valAcc)) : shallow.valAcc;
  const lineWins = meta.line.valAcc >= Math.max(...depth.map((d) => d.valAcc));
  const peaks = depth.map((d) => `step ${d.bestStep} with ${d.blocks} block${d.blocks === 1 ? "" : "s"}`).join(", ");
  return (
    <div className="prose">
      <p>
        <b>Not always.</b> One block can only bend so much. It can't carve a pocket around a single tumor, so it stays close to the pattern:{" "}
        {pct(shallow.trainAcc)} on training data, {pct(shallow.valAcc)} on unseen data.
        {memorizers.length > 0 && (
          <>
            {" "}
            With {memorizers.map((d) => d.blocks).join(", ")} blocks there are enough folds to memorize every training tumor:
            100% on training data, and as low as {pct(deepVal)} on unseen data.
          </>
        )}
      </p>
      <p>
        Deeper networks also overfit <em>sooner</em>. Their best moment on unseen data came at {peaks}. The more blocks,
        the earlier you'd have to stop.
        {lineWins && (
          <>
            {" "}
            And on unseen tumors, the plain straight line ({pct(meta.line.valAcc)}) does about as well as any of them.
            That doesn't mean lines beat networks. It means that on <em>this</em> data, the extra bending bought nothing.
          </>
        )}
      </p>
      <p>
        Section 05 showed that size alone can't bend space; ReLU does the bending. Here's the flip side: once a network
        <em> can</em> bend, more size gives it more places to bend in the wrong way.
      </p>
      <p>
        <b>And on a real-life dataset?</b> The classes overlap, so there's no perfect boundary to find. 100% on the training
        data isn't success here; it's a sign that the network memorized.
      </p>
      <p className="callout">
        Depth gives a network more ways to bend space. On the moons, the data needed those bends. Here, the extra bends went
        into the noise. The training score can't tell you which situation you're in. Only data the network has never seen
        can.
      </p>
    </div>
  );
}

function Takeaways() {
  return (
    <div className="prose">
      <h3>What to take away</h3>
      <ol className="takeaways">
        <li>
          <b>More layers mean more ability to bend, not better answers.</b> Whether that helps depends on whether the data
          needs the bends.
        </li>
        <li>
          <b>Depth can't beat overlap.</b> Two identical inputs always land in the same place, however many layers they pass
          through. Where the classes overlap, some mistakes are the right answer.
        </li>
        <li>
          <b>Training accuracy can't reveal overfitting.</b> Keep some data back. When the training score keeps rising but
          the unseen score falls, the network has started memorizing.
        </li>
        <li>
          <b>Overfitting is visible in the transformation.</b> In the input, it shows up as pockets around single points. In{" "}
          <span className="l3">h₃</span>, it shows up as violent folding that drags neighbours to the wrong side.
        </li>
        <li>
          <b>So choose depth by the score on unseen data.</b> Use it to decide when to stop training, too.
        </li>
      </ol>

      <h3>Questions worth asking next</h3>
      <ul className="caveats questions">
        <li>When the network gets a point wrong, how can you tell whether it's the model's fault or the data's?</li>
        <li>
          If 100% is impossible, how would you know the best score that <em>is</em> possible?
        </li>
        <li>
          Would more training data help? (The overlap won't go away, but a single unlucky point stops being worth a pocket.)
        </li>
        <li>
          Could we make a network <em>prefer</em> gentle bends unless the data demands more? (Look up early stopping,
          regularization and dropout.)
        </li>
        <li>With 100 features you can't look at the boundary at all. What would you watch instead?</li>
      </ul>
    </div>
  );
}

function BehindTheScenes({ model }: { model: MessyModel }) {
  const { meta } = model.data;
  return (
    <div className="prose">
      <details className="behind">
        <summary>Behind the scenes: the depth experiment</summary>
        <p>
          <b>Data:</b> {meta.dataset} ({meta.source}), two of its features: <i>{meta.features[0]}</i> and{" "}
          <i>{meta.features[1]}</i>. A random, class-balanced set of {meta.nTrain} tumors is used for training and the other{" "}
          {meta.nVal} are held out. Both features are standardized using the training tumors only.
        </p>
        <p>
          <b>Networks:</b> the same blocks as the rest of this page (2 → {meta.hidden} ReLU → 2), with the same near-identity
          start. Unlike the moons network, there's <em>no</em> smoothness penalty, so nothing holds it back. Full-batch Adam,
          learning rate {meta.learningRate}, {meta.steps} steps. One seed and one data split per depth, so small differences
          between depths are not meaningful.
        </p>
        <p>
          <b>Overlap rings</b> mark points where most of their 15 nearest neighbours have the other label.
        </p>
        <p className="muted">This is a teaching example built from two measurements. It is not a diagnostic tool.</p>
      </details>
    </div>
  );
}

export function Beyond() {
  const state = useMessyData();
  return (
    <section className="section section--scrolly beyond" id="beyond">
      <SegueDeck />
      <div className="prose">
        <h2>
          <span className="num">09</span>Are more layers always better?
        </h2>
        <p>
          On the moons, each block bent space a bit more and made the classes easier to separate. So it's tempting to
          conclude that <em>more layers means a better network</em>.
        </p>
        <p>
          The moons can't test that: there's a clean gap between the classes, so extra bending costs nothing. To see whether
          depth can hurt, we need data without a gap. That raises a second question:{" "}
          <b>what happens on a real-life dataset?</b> We'll use one where the two classes overlap.
        </p>
      </div>
      {state.status === "loading" && <div className="boot">Loading the depth experiment…</div>}
      {state.status === "error" && <div className="boot boot--error">{state.message}</div>}
      {state.status === "ready" && (
        <>
          <DataIntro model={state.model} />
          <ExperimentIntro model={state.model} />
          <DepthCompare model={state.model} />
          <div className="prose">
            <p>
              With more blocks, the training score goes up and the unseen score goes <em>down</em>. Why would more layers do
              that? Let's watch the {state.model.data.run.blocks}-block network train.
            </p>
          </div>
          <OverfitScrolly model={state.model} />
          <OverfitExplorer model={state.model} />
          <div className="prose beyond__depthhead">
            <h3>So, are more layers better? And what did real data change?</h3>
          </div>
          <DepthProse model={state.model} />
          <Takeaways />
          <BehindTheScenes model={state.model} />
        </>
      )}
    </section>
  );
}
