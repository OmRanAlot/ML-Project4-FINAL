/** Unseen accuracy of every run on a 50%–100% axis, so a lucky or unlucky start is visible. */
import { pct } from "../../lib/shapes";

const WIDTH = 120;
const HEIGHT = 16;
const PAD = 5;
const MIN_ACC = 0.5;

export function RunDots({ accs }: { accs: readonly number[] }) {
  const x = (a: number) => PAD + ((Math.max(a, MIN_ACC) - MIN_ACC) / (1 - MIN_ACC)) * (WIDTH - 2 * PAD);
  const lo = pct(Math.min(...accs));
  const hi = pct(Math.max(...accs));
  return (
    <svg
      className="rundots"
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      width={WIDTH}
      height={HEIGHT}
      role="img"
      aria-label={`Unseen accuracy across ${accs.length} runs: ${lo} to ${hi}`}
    >
      <line x1={PAD} x2={WIDTH - PAD} y1={HEIGHT / 2} y2={HEIGHT / 2} />
      {accs.map((a, i) => (
        <circle key={i} cx={x(a)} cy={HEIGHT / 2} r={3.5} />
      ))}
    </svg>
  );
}
