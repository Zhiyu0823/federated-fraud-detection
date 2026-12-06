import { useState } from "react";
import { FADED, FED_COLOR, LOCAL_COLOR, pct } from "../evaluationFormat";

// FPR (a fraction) as a percentage, three decimals, e.g. 0.000282 -> "0.028%".
const fprText = (v) => (v === null || v === undefined ? "n/a" : `${(v * 100).toFixed(3)}%`);

// Compact per-scenario tooltip. The change is the API's mean of the per-seed
// changes, not recomputed from the two mean FPRs. Visual only: screen
// readers get the full description from the chart's aria-label.
function BarTooltip({ row, style }) {
  const v = row.value;
  const direction = v === null || v === undefined || v === 0 ? "" : v > 0 ? "fewer false positives" : "more false positives";
  return (
    <div className="chart-tooltip dot-plot-tooltip" style={style} aria-hidden="true">
      <div className="chart-tooltip-title">{row.label}</div>
      <div className="dot-plot-tooltip-row">
        <span><span className="legend-dot fed" />Federated FPR</span>
        <strong>{fprText(row.fed)}</strong>
      </div>
      <div className="dot-plot-tooltip-row">
        <span><span className="legend-dot local" />Local FPR</span>
        <strong>{fprText(row.local)}</strong>
      </div>
      <div className="dot-plot-tooltip-row diff">
        <span>FPR change vs Local</span>
        <strong>{pct(v, 1)}</strong>
      </div>
      {direction && <div className="dot-plot-tooltip-note">{direction} · mean of per-seed changes</div>}
    </div>
  );
}

// Diverging bars of the FPR reduction of Federated vs Local (mean over
// runs). Right of zero (blue): fewer false alarms than Local; left (orange):
// more. With `highlight` (a row label) every row stays visible, the
// highlighted one is emphasised and the others are faded.
export default function FprReductionBars({ rows, highlight = null, ariaLabel }) {
  const [hover, setHover] = useState(null);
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
  const rowY = (i) => top + i * rowHeight + rowHeight / 2;
  // Tooltip beside the bar, on whichever side has more room.
  const tooltipStyle = (row, i) => {
    const v = row.value ?? 0;
    const startX = (x(Math.min(0, v)) / width) * 100;
    const endX = (x(Math.max(0, v)) / width) * 100;
    const side = 100 - endX >= startX
      ? { left: `calc(${endX}% + 14px)` }
      : { right: `calc(${100 - startX}% + 14px)` };
    return { ...side, top: `${(rowY(i) / height) * 100}%` };
  };

  return (
    <div className="table-wrap">
      <div className="dot-plot" onMouseLeave={() => setHover(null)}>
        <svg viewBox={`0 0 ${width} ${height}`} className="eval-chart" role="img" aria-label={ariaLabel}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={top - 6} y2={height - 22} stroke={t === 0 ? "#10233d" : "#e6ebf1"} />
              <text x={x(t)} y={height - 6} textAnchor="middle" className="chart-tick">{pct(t, 0)}</text>
            </g>
          ))}
          {rows.map((row, i) => {
            const y = rowY(i);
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
                {/* Full-row hover area, larger than the bar. */}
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
        {hover !== null && rows[hover] && <BarTooltip row={rows[hover]} style={tooltipStyle(rows[hover], hover)} />}
      </div>
    </div>
  );
}
