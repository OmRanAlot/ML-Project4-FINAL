import { lazy, Suspense } from "react";
import { NetworkProvider } from "./context/NetworkContext";
import { Hero } from "./sections/Hero";
import { Challenge, TheIdea } from "./sections/Challenge";
import { InsideBlock } from "./sections/InsideBlock";
import { ThroughDepth } from "./sections/ThroughDepth";
import { ThroughTraining } from "./sections/ThroughTraining";
import { WhyRelu } from "./sections/WhyRelu";

// three.js is heavy; load the 3D section on demand.
const Tower = lazy(() => import("./sections/Tower").then((m) => ({ default: m.Tower })));
import { Payoff } from "./sections/Payoff";
import { Recap } from "./sections/Recap";
import { Beyond } from "./sections/Beyond";

export function App() {
  return (
    <NetworkProvider>
      <main>
        <Hero />
        <Challenge />
        <TheIdea />
        <InsideBlock />
        <ThroughDepth />
        <ThroughTraining />
        <WhyRelu />
        <Suspense fallback={<div className="boot">Loading the 3D view…</div>}>
          <Tower />
        </Suspense>
        <Payoff />
        <Recap />
        <Beyond />
        <footer className="footer"><a className="footer no-underline" target="_blank" href="https://github.com/OmRanAlot">Om Rana</a> · CS375H · Made with React, D3 and three.js</footer>
      </main>
    </NetworkProvider>
  );
}
