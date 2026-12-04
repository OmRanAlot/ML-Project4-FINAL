/** A small (i) whose explanation shows on hover, keyboard focus or tap. */
import { useId, type ReactNode } from "react";

interface InfoTipProps {
  label: string;
  children: ReactNode;
}

export function InfoTip({ label, children }: InfoTipProps) {
  const id = useId();
  return (
    <span className="infotip">
      <button type="button" className="infotip__btn" aria-label={label} aria-describedby={id}>
        i
      </button>
      <span className="infotip__text" role="tooltip" id={id}>
        {children}
      </span>
    </span>
  );
}
