import { useEffect, useState } from "react";
import { createMessyModel, isMessyData, type MessyModel } from "../lib/messy";

export type MessyLoadState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; model: MessyModel };

/** Loads public/data/messy.json (the real-data epilogue) once, independently of the main network. */
export function useMessyData(): MessyLoadState {
  const [state, setState] = useState<MessyLoadState>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;
    fetch(`${import.meta.env.BASE_URL}data/messy.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`Could not load the real-data network (HTTP ${res.status}).`);
        return res.json();
      })
      .then((json: unknown) => {
        if (!isMessyData(json)) throw new Error("The real-data file is malformed. Re-run `npm run train:messy`.");
        if (!cancelled) setState({ status: "ready", model: createMessyModel(json) });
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
