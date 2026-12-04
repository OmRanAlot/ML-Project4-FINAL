/** The network's outline: one bar per block, taller for more neurons (log scale). */
const BAR = 12;
const GAP = 8;
const HEIGHT = 40;
const MAX_LOG = Math.log2(10000) + 1;

export function NetGlyph({ widths }: { widths: readonly number[] }) {
  const total = widths.length * (BAR + GAP) - GAP;
  return (
    <svg
      className="netglyph"
      width={total}
      height={HEIGHT}
      viewBox={`0 0 ${total} ${HEIGHT}`}
      role="img"
      aria-label={`Neurons per layer: ${widths.join(", ")}`}
    >
      {widths.map((w, i) => {
        const h = ((Math.log2(w) + 1) / MAX_LOG) * HEIGHT;
        return <rect key={i} x={i * (BAR + GAP)} y={(HEIGHT - h) / 2} width={BAR} height={h} rx={2} />;
      })}
    </svg>
  );
}
