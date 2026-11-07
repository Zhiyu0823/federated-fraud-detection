import { FADED, FED_COLOR, LOCAL_COLOR, pct } from "../evaluationFormat";

// Diverging bars of the FPR reduction of Federated vs Local (mean over
// runs). Right of zero (blue): fewer false alarms than Local; left (orange):
// more. With `highlight` (a row label) every row stays visible, the
// highlighted one is emphasised and the others are faded.
export default function FprReductionBars({ rows, highlight = null, ariaLabel }) {
  const extent = Math.max(...rows.map((r) => Math.abs(r.value ?? 0))) + 10;
  const bound = Math.ceil(extent / 10) * 10;
  const width = 560;
  const rowHeight = 38;
  const left = 128;
  const right = 84;
  const top = 26;
  const height = top + rows.length * rowHeight + 22;
  const x = (v) => left + ((v + bound) / (2 * bound)) * (width - left - right);
  const ticks = [-bound, -bound / 2, 0, bound / 2, bound];

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="eval-chart" role="img" aria-label={ariaLabel}>
      <title>{ariaLabel}</title>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={top - 6} y2={height - 22} stroke={t === 0 ? "#10233d" : "#e6ebf1"} />
          <text x={x(t)} y={height - 6} textAnchor="middle" className="chart-tick">{pct(t, 0)}</text>
        </g>
      ))}
      {rows.map((row, i) => {
        const y = top + i * rowHeight + rowHeight / 2;
        const v = row.value ?? 0;
        const x0 = x(Math.min(0, v));
        const selected = highlight === row.label;
        return (
          <g key={row.label} opacity={highlight && !selected ? FADED : 1}>
            {selected && <rect x={0} y={y - rowHeight / 2 + 2} width={width} height={rowHeight - 4} rx={4} className="chart-selected-row" />}
            <text x={4} y={y + 4} className={`chart-label${selected ? " selected" : ""}`}>
              {row.label}
              {row.base && <tspan className="chart-tick"> (base)</tspan>}
            </text>
            <rect x={x0} y={y - 9} width={Math.abs(x(v) - x(0))} height={18} rx={3} fill={v < 0 ? LOCAL_COLOR : FED_COLOR} />
            <text x={width - right + 10} y={y + 4} className={`chart-value${selected ? " selected" : ""}`}>{pct(row.value, 1)}</text>
          </g>
        );
      })}
    </svg>
  );
}
