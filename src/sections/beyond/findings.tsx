/** The text of section 09: how to read the experiments and what each one shows. */
import { InfoTip } from "../../components/InfoTip";
import { pct, shapeName, type ShapeResult, type ShapesData } from "../../lib/shapes";

interface FindingsProps {
  data: ShapesData;
}

const best = (r: ShapeResult): number => Math.max(...r.testAccs);

/** Find a same-width, three-layer result. */
function uniform(data: ShapesData, width: number): ShapeResult {
  const hit = data.width.find((r) => r.widths[0] === width);
  if (!hit) throw new Error(`shapes.json has no ${width}-neuron result`);
  return hit;
}

export function Setup({ data }: FindingsProps) {
  const { meta } = data;
  const [c0, c1] = meta.classNames;
  return (
    <div className="prose">
      <h3>The setup</h3>
      <p>
        The moons have a clean gap between the classes, so almost any network solves them. Here we use a real dataset where
        the classes overlap: <b>breast tumors</b> that doctors diagnosed as <span className="c0">{c0}</span> (not cancer) or{" "}
        <span className="c1">{c1}</span> (cancer). Each dot is one tumor: across is its <b>{meta.features[0]}</b> (the average
        size of its cell nuclei), up is its <b>{meta.features[1]}</b> (how uneven their shading is).
      </p>
      <p>
        A layer is the same block as before: 2 numbers → <b>N neurons</b> → ReLU → 2 numbers. We change how many blocks there
        are and how big N is, and nothing else. Each network is trained <b>{meta.seeds} times</b> from different random
        starts, and we report average accuracy on the tumors it trained on and on <b>unseen</b> tumors.{" "}
        <InfoTip label="What does unseen mean?">
          Each network trains on {meta.nTrain} tumors. The other {meta.nTest} are kept aside to check how it does on new ones.
        </InfoTip>
      </p>
      <p>
        <b>How to read it:</b> purple bars show the neurons in each layer (log scale). The plot is the first run (unless the card says otherwise), with its
        training tumors. Green dots are the unseen scores of all {meta.seeds} runs, from 50% on the left to 100% on the right.
      </p>
      <p>
        <b>See the plane shift:</b> press play under a plot to push its grid and tumors through the layers, one at a time. The
        curved boundary is drawn on the original plane; after the last layer, the straight line does the same job. With no
        smoothness penalty the plane can stretch a lot, so the view zooms out to fit and the caption says by how much.
      </p>
    </div>
  );
}

export function DepthFindings({ data }: FindingsProps) {
  const first = data.depth[0];
  const last = data.depth[data.depth.length - 1];
  return (
    <div className="prose">
      <p>
        <b>More layers fit the training tumors better and did worse on unseen ones.</b> Going from 1 layer to{" "}
        {last.widths.length}, training accuracy rose from {pct(first.trainAcc)} to {pct(last.trainAcc)}, while unseen accuracy
        fell from {pct(first.testAcc)} to {pct(last.testAcc)}.
      </p>
      <p>
        Look at the boundary: one layer makes a gentle curve. More layers add bends that wrap around individual tumors. Since
        the classes overlap, those bends don't carry over to new tumors.
      </p>
    </div>
  );
}

export function WidthFindings({ data }: FindingsProps) {
  const [one, four, sixteen, w128, w512, w2048] = [1, 4, 16, 128, 512, 2048].map((w) => uniform(data, w));
  return (
    <div className="prose">
      <p>
        <b>1 neuron is too few.</b> If the ReLU in any layer outputs 0 for every tumor, they all land on the same spot and
        nothing gets through. Training can't repair it, because a neuron that's always off gets no signal to change. Most runs
        end there and give every tumor the same answer. The best run reached {pct(best(one))} on unseen tumors, about what a
        straight line gets ({pct(data.line.testAcc)}).
      </p>
      <p>
        <b>4 neurons did best on unseen tumors</b>, at {pct(four.testAcc)} on average, with 16 close behind (
        {pct(sixteen.testAcc)}). They don't have enough bends to chase every tumor.
      </p>
      <p>
        <b>From 128 up, every run fits the training tumors perfectly, and unseen accuracy is lower</b>: {pct(w128.testAcc)} at
        128 and {pct(w512.testAcc)} at 512. It doesn't keep falling, though: 2048 is at {pct(w2048.testAcc)}, the same as 128
        give or take the spread between runs. Wider networks also fit faster: {Math.round(data.meta.reachAcc * 100)}% training
        by step {w128.reachedStep} at 128, and step {w2048.reachedStep} at 2048.
      </p>
    </div>
  );
}

export function ShapeFindings({ data }: FindingsProps) {
  const big = data.shapes.slice(0, 4);
  const small = data.shapes.slice(4);
  const range = (rs: readonly ShapeResult[]) => {
    const accs = rs.map((r) => r.testAcc);
    return `${pct(Math.min(...accs))} to ${pct(Math.max(...accs))}`;
  };
  return (
    <div className="prose">
      <p>
        <b>The order hardly matters for the score.</b> The four big networks average {range(big)} on unseen tumors. The growing
        ones are slightly ahead, but by about as much as runs of the same network differ from each other.
      </p>
      <p>
        <b>Order does change how fast they fit.</b> Networks that start wide got there sooner:{" "}
        {big.map((r) => `${shapeName(r.widths)} by step ${r.reachedStep}`).join("; ")}.
      </p>
      <p>
        <b>Total size matters more than order.</b> The small pair averages {range(small)}, above all four big ones.
      </p>
    </div>
  );
}

export function Takeaways({ data }: FindingsProps) {
  return (
    <div className="prose beyond__depthhead">
      <h3>So, more layers or more neurons?</h3>
      <ol className="takeaways">
        <li>
          <b>On this data, neither.</b> Both made the training score better and the unseen score worse.
        </li>
        <li>
          <b>But you can go too small.</b> With 1 neuron per layer, most runs learned nothing.
        </li>
        <li>
          <b>Growing or shrinking hardly mattered.</b> How big the network was mattered more than the order.
        </li>
        <li>
          <b>A plain straight line was as good as anything here</b>, at {pct(data.line.testAcc)} on unseen tumors.
        </li>
      </ol>
      <p className="callout">
        Size gives a network more ways to bend space. The moons needed those bends. Where real classes overlap, no amount of
        bending can separate them, so the extra bends go into the individual points.
      </p>
    </div>
  );
}

export function BehindTheScenes({ data }: FindingsProps) {
  const { meta } = data;
  return (
    <div className="prose">
      <details className="behind">
        <summary>Behind the scenes: the experiments</summary>
        <p>
          Wisconsin Diagnostic Breast Cancer data (scikit-learn), two of its measurements. Full-batch Adam, learning rate{" "}
          {meta.learningRate}, {meta.steps} steps, the same for every network. Every block starts as close to "do nothing" as
          its neurons allow; with 1 or 4 neurons that's not very close. Unlike the main network, there's <em>no</em> smoothness
          penalty, so each network bends however it likes.
        </p>
        <p>
          Every block squeezes back down to 2 numbers, so neurons never connect directly to the next layer's neurons. A network
          without that squeeze might behave differently. All runs share the same training tumors, so differences of a point or
          two shouldn't be taken too seriously.
        </p>
        <p className="muted">This is a teaching example, not a diagnostic tool.</p>
      </details>
    </div>
  );
}
