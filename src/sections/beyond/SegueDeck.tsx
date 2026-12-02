/**
 * Pinned "presentation" lead-in to Section 09, built on the same Scrolly as Section 04:
 * the meme stage stays pinned on the left and crossfades between slides, while the text
 * card on the right swaps one slide at a time. The ticks above the card jump between slides.
 */
import type { ReactNode } from "react";
import { Scrolly } from "../../components/Scrolly";
import { clamp } from "../../lib/geometry";
import { Meme } from "./Meme";
import { SEGUE_SLIDES, type SegueSlide } from "./segueSlides";

/** How much the active meme slowly zooms while you scroll through its slide. */
const DRIFT_ZOOM = 0.05;

function SlideCard({ slide }: { slide: SegueSlide }) {
  return (
    <div className="segue__card">
      {slide.kicker && <p className="kicker segue__kicker">{slide.kicker}</p>}
      <h3 className="segue__line">{slide.line}</h3>
      {slide.sub && <p className="segue__sub">{slide.sub}</p>}
    </div>
  );
}

function MemeStage({ t, active }: { t: number; active: number }) {
  const within = clamp(t - active, 0, 1);
  return (
    <div className="segue__stage">
      {SEGUE_SLIDES.map((slide, i) => {
        const state = i === active ? "is-active" : i < active ? "is-past" : "";
        const zoom = i === active ? 1 + within * DRIFT_ZOOM : 1;
        return (
          <figure key={slide.line} className={`segue__figure ${state}`} aria-hidden={i !== active}>
            <div className="segue__frame" style={{ ["--zoom" as string]: zoom }}>
              {slide.image ? (
                <Meme image={slide.image} alt={slide.alt} />
              ) : (
                <p className="segue__bigline">{slide.kicker ?? slide.line}</p>
              )}
            </div>
          </figure>
        );
      })}
    </div>
  );
}

export function SegueDeck() {
  const steps: ReactNode[] = SEGUE_SLIDES.map((slide) => <SlideCard key={slide.line} slide={slide} />);
  return <Scrolly steps={steps} graphic={(t, active) => <MemeStage t={t} active={active} />} />;
}
