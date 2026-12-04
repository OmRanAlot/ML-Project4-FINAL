/**
 * Epilogue after the recap: what changes when the network gets deeper, wider, or tapered?
 * Same real, overlapping data throughout; only the number of layers and the neurons per layer change.
 */
import { useShapesData } from "../hooks/useShapesData";
import { pct, shapeName, type ShapeResult, type ShapesData } from "../lib/shapes";
import { NetScrolly } from "./beyond/NetScrolly";
import { SegueDeck } from "./beyond/SegueDeck";
import { BehindTheScenes, DepthFindings, Setup, ShapeFindings, Takeaways, WidthFindings } from "./beyond/findings";

const blocksTitle = (r: ShapeResult): string => `${r.widths.length} layer${r.widths.length === 1 ? "" : "s"}`;
const neuronsTitle = (r: ShapeResult): string => `${r.widths[0]} neuron${r.widths[0] === 1 ? "" : "s"} per layer`;
const taperTitle = (r: ShapeResult): string => shapeName(r.widths);

function Experiments({ data }: { data: ShapesData }) {
  return (
    <>
      <Setup data={data} />
      <div className="prose beyond__depthhead">
        <h3>Experiment 1: change the depth</h3>
        <p>
          Every layer has 128 neurons. Only the number of layers changes: {data.depth.map((r) => r.widths.length).join(", ")}.
          For comparison, a plain straight line with no layers gets {pct(data.line.trainAcc)} on the training
          tumors and {pct(data.line.testAcc)} on unseen ones.
        </p>
      </div>
      <NetScrolly data={data} results={data.depth} titleOf={blocksTitle} />
      <DepthFindings data={data} />

      <div className="prose beyond__depthhead">
        <h3>Experiment 2: change the number of neurons</h3>
        <p>
          Now there are always 3 layers, and all three have the same number of neurons:{" "}
          {data.width.map((r) => r.widths[0]).join(", ")}.
        </p>
      </div>
      <NetScrolly data={data} results={data.width} titleOf={neuronsTitle} />
      <WidthFindings data={data} />

      <div className="prose beyond__depthhead">
        <h3>Experiment 3: a different number in each layer</h3>
        <p>
          Still 3 layers, but now they grow or shrink. Each growing network sits next to its mirror image. Both have exactly
          the same neurons and the same count of numbers to learn, so only the <em>order</em> differs.
        </p>
      </div>
      <NetScrolly data={data} results={data.shapes} titleOf={taperTitle} perStep={2} />
      <ShapeFindings data={data} />
      <Takeaways data={data} />
      <BehindTheScenes data={data} />
    </>
  );
}

export function Beyond() {
  const state = useShapesData();
  return (
    <section className="section section--scrolly beyond" id="beyond">
      <SegueDeck />
      <div className="prose">
        <h2>
          <span className="num">09</span>More layers or more neurons?
        </h2>
        <p>
          The network on this page has 3 layers of 128 neurons. Each layer bent space a bit more and made the moons easier to
          separate. So would <em>more layers</em> be better? Would <em>more neurons</em>? And does it matter where you put
          them?
        </p>
      </div>
      {state.status === "loading" && <div className="boot">Loading the experiments…</div>}
      {state.status === "error" && <div className="boot boot--error">{state.message}</div>}
      {state.status === "ready" && <Experiments data={state.data} />}
    </section>
  );
}
