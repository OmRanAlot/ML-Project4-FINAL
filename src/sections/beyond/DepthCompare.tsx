/** The depth experiment behind "are more layers better?" Same data, same training budget, different depths. */
import { useMemo } from "react";
import { Plane2D } from "../../components/Plane2D";
import { VAL_COLOR } from "../../components/TrainValChart";
import { fitLogisticLine } from "../../lib/geometry";
import { sigmoid } from "../../lib/mlp";
import type { MessyModel } from "../../lib/messy";
import type { Extent, Line } from "../../lib/types";
import { FIELD_RES, pct } from "./shared";

interface Cell {
  key: string;
  title: string;
  field: Float32Array;
  trainAcc: number;
  valAcc: number;
  note: string;
}

function lineField(line: Line, ext: Extent, res: number): Float32Array {
  const out = new Float32Array(res * res);
  for (let j = 0; j < res; j++) {
    const y = ext.cy + ext.half - ((j + 0.5) / res) * 2 * ext.half;
    for (let i = 0; i < res; i++) {
      const x = ext.cx - ext.half + ((i + 0.5) / res) * 2 * ext.half;
      out[j * res + i] = sigmoid(line.a * x + line.b * y + line.c);
    }
  }
  return out;
}

function useCells(model: MessyModel): Cell[] {
  return useMemo(() => {
    const { meta } = model.data;
    const train = model.reps(0)[0].subarray(0, 2 * model.nTrain);
    const line = fitLogisticLine(train, model.labels.slice(0, model.nTrain), 3000);
    const lineCell: Cell = {
      key: "line",
      title: "no blocks (a straight line)",
      field: lineField(line, model.inputExtent, FIELD_RES),
      trainAcc: meta.line.trainAcc,
      valAcc: meta.line.valAcc,
      note: "can't bend at all",
    };
    const depthCells = model.data.depth.map((d, i) => ({
      key: `d${d.blocks}`,
      title: `${d.blocks} block${d.blocks === 1 ? "" : "s"}`,
      field: model.depthField(i, FIELD_RES),
      trainAcc: d.trainAcc,
      valAcc: d.valAcc,
      note: `best on unseen data at step ${d.bestStep}`,
    }));
    return [lineCell, ...depthCells];
  }, [model]);
}

export function DepthCompare({ model }: { model: MessyModel }) {
  const cells = useCells(model);
  const train = model.reps(0)[0].subarray(0, 2 * model.nTrain);
  const labels = useMemo(() => model.labels.slice(0, model.nTrain), [model.labels, model.nTrain]);
  const ext = model.inputExtent;
  const bestVal = Math.max(...cells.map((c) => c.valAcc));

  return (
    <div className="depthcmp" role="list">
      {cells.map((c) => (
        <div className="depthcmp__cell" role="listitem" key={c.key}>
          <h4>{c.title}</h4>
          <Plane2D
            className="plane--small"
            positions={train}
            labels={labels}
            extent={ext}
            field={{ values: c.field, res: FIELD_RES, extent: ext, contour: true, opacity: 0.9 }}
            pointRadius={2.2}
            ariaLabel={`Decision boundary with ${c.title}`}
          />
          <dl className="depthcmp__nums">
            <div>
              <dt>training</dt>
              <dd>{pct(c.trainAcc)}</dd>
            </div>
            <div>
              <dt>unseen</dt>
              <dd style={{ color: c.valAcc === bestVal ? VAL_COLOR : undefined }}>{pct(c.valAcc)}</dd>
            </div>
          </dl>
          <p className="depthcmp__note">{c.note}</p>
        </div>
      ))}
    </div>
  );
}
