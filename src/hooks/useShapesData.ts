import { useEffect, useState } from "react";
import { isShapesData, type ShapesData } from "../lib/shapes";

export type ShapesLoadState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; data: ShapesData };

/** Loads public/data/shapes.json (section 09's experiments) once. */
export function useShapesData(): ShapesLoadState {
  const [state, setState] = useState<ShapesLoadState>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;
    fetch(`${import.meta.env.BASE_URL}data/shapes.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`Could not load the depth and neuron experiments (HTTP ${res.status}).`);
        return res.json();
      })
      .then((json: unknown) => {
        if (!isShapesData(json)) throw new Error("The experiment file is malformed. Re-run `npm run train:shapes`.");
        if (!cancelled) setState({ status: "ready", data: json });
      })
      .catch((err: unknown) => {
        if (!cancelled) setState({ status: "error", message: err instanceof Error ? err.message : String(err) });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return state;
}
