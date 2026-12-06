import { useState } from "react";
import { FADED, FED_COLOR, LOCAL_COLOR } from "../evaluationFormat";

// One row per scenario: Local (orange) and Federated (blue) mean F1,
// joined by a thin line. With `highlight` (a row label) every row stays
// visible, the highlighted one is emphasised and the others are faded.
// When the two markers would overlap, they are drawn slightly above
// (Federated) and below (Local) the row line, at their exact x-values, so
// both stay visible.
// Vertical shift (px) of each marker when the two would overlap.
const OVERLAP_OFFSET = 4;

// Compact per-scenario tooltip. Values are the unrounded means; the
// difference is computed before rounding. Visual only: screen readers get
// the full description from the chart's aria-label.
function DotTooltip({ row, style }) {
  const diff = row.fed - row.local;
  return (
    <div className="chart-tooltip dot-plot-tooltip" style={style} aria-hidden="true">
      <div className="chart-tooltip-title">{row.label}</div>
      <div className="dot-plot-tooltip-row">
        <span><span className="legend-dot fed" />Federated F1</span>
        <strong>{row.fed.toFixed(3)}</strong>
      </div>
      <div className="dot-plot-tooltip-row">
        <span><span className="legend-dot local" />Local F1</span>
        <strong>{row.local.toFixed(3)}</strong>
      </div>
      <div className="dot-plot-tooltip-row diff">
        <span>Difference (Fed − Local)</span>
        <strong>{diff >= 0 ? "+" : "−"}{Math.abs(diff).toFixed(3)}</strong>
      </div>
    </div>
  );
}

export default function F1DotPlot({ rows, highlight = null, domain = [0.55, 0.85], ariaLabel }) {
  const [hover, setHover] = useState(null);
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
  const rowY = (i) => top + i * rowHeight + rowHeight / 2;
  // Tooltip beside the row's markers, on whichever side has more room.
  const tooltipStyle = (row, i) => {
    const minX = (x(Math.min(row.fed, row.local)) / width) * 100;
    const maxX = (x(Math.max(row.fed, row.local)) / width) * 100;
    const side = maxX < 50 ? { left: `calc(${maxX}% + 14px)` } : { right: `calc(${100 - minX}% + 14px)` };
    return { ...side, top: `${(rowY(i) / height) * 100}%` };
  };

  return (
    <div className="table-wrap">
      <div className="dot-plot" onMouseLeave={() => setHover(null)}>
        <svg viewBox={`0 0 ${width} ${height}`} className="eval-chart" role="img" aria-label={ariaLabel}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={top - 6} y2={height - 22} stroke="#e6ebf1" />
              <text x={x(t)} y={height - 6} textAnchor="middle" className="chart-tick">{t.toFixed(2)}</text>
            </g>
          ))}
          <text x={width - right + 10} y={14} className="chart-tick">Fed · Local</text>
          {rows.map((row, i) => {
            const y = rowY(i);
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
                {/* Full-row hover area, larger than the markers. */}
                <rect
                  x={0}
                  y={y - rowHeight / 2}
                  width={width}
                  height={rowHeight}
                  fill="transparent"
                  onMouseEnter={() => setHover(i)}
                  onClick={() => setHover(i)}
                />
              </g>
            );
          })}
        </svg>
        {hover !== null && rows[hover] && <DotTooltip row={rows[hover]} style={tooltipStyle(rows[hover], hover)} />}
      </div>
    </div>
  );
}
