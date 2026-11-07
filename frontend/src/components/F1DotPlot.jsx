import { FADED, FED_COLOR, LOCAL_COLOR } from "../evaluationFormat";

// One row per scenario: Local (orange) and Federated (blue) mean F1,
// joined by a thin line. With `highlight` (a row label) every row stays
// visible, the highlighted one is emphasised and the others are faded.
// When the two markers would overlap, they are drawn slightly above
// (Federated) and below (Local) the row line, at their exact x-values, so
// both stay visible.
// Vertical shift (px) of each marker when the two would overlap.
const OVERLAP_OFFSET = 4;

export default function F1DotPlot({ rows, highlight = null, domain = [0.55, 0.85], ariaLabel }) {
  const lo = Math.min(domain[0], ...rows.flatMap((r) => [r.fed, r.local]));
  const hi = Math.max(domain[1], ...rows.flatMap((r) => [r.fed, r.local]));
  const width = 560;
  const rowHeight = 38;
  const left = 128;
  const right = 118;
  const top = 26;
  const height = top + rows.length * rowHeight + 22;
  const x = (v) => left + ((v - lo) / (hi - lo)) * (width - left - right);
  const ticks = [];
  for (let t = Math.ceil(lo * 20) / 20; t <= hi + 1e-9; t += 0.05) ticks.push(Number(t.toFixed(2)));

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="eval-chart" role="img" aria-label={ariaLabel}>
      <title>{ariaLabel}</title>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={top - 6} y2={height - 22} stroke="#e6ebf1" />
          <text x={x(t)} y={height - 6} textAnchor="middle" className="chart-tick">{t.toFixed(2)}</text>
        </g>
      ))}
      <text x={width - right + 10} y={14} className="chart-tick">Fed · Local</text>
      {rows.map((row, i) => {
        const y = top + i * rowHeight + rowHeight / 2;
        const selected = highlight === row.label;
        const offset = Math.abs(x(row.fed) - x(row.local)) < 10 ? OVERLAP_OFFSET : 0;
        return (
          <g key={row.label} opacity={highlight && !selected ? FADED : 1}>
            {selected && <rect x={0} y={y - rowHeight / 2 + 2} width={width} height={rowHeight - 4} rx={4} className="chart-selected-row" />}
            <text x={4} y={y + 4} className={`chart-label${selected ? " selected" : ""}`}>
              {row.label}
              {row.base && <tspan className="chart-tick"> (base)</tspan>}
            </text>
            <line x1={x(row.local)} x2={x(row.fed)} y1={y} y2={y} stroke="#9aa7b5" strokeWidth={1.5} />
            <circle cx={x(row.local)} cy={y + offset} r={6} fill={LOCAL_COLOR} />
            <circle cx={x(row.fed)} cy={y - offset} r={6} fill={FED_COLOR} />
            <text x={width - right + 10} y={y + 4} className={`chart-value${selected ? " selected" : ""}`}>
              {row.fed.toFixed(3)} · {row.local.toFixed(3)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
