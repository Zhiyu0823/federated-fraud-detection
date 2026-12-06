import InfoHint from "./InfoHint";
import { formatProbability } from "../formatters";

const clampPercent = (value) => Math.min(100, Math.max(0, value * 100));

// The model-estimated fraud probability on a 0-100% bar, with a marker at the
// official classification threshold. Both values come from the API response.
// thresholdText/thresholdRule are the display strings from thresholdDisplay().
export default function ProbabilityIndicator({ probability, threshold, thresholdText, thresholdRule, flagged }) {
  const value = formatProbability(probability);
  const position = clampPercent(threshold);
  // The label sits on the inner side of the marker, so it never leaves the card.
  const labelStyle = position > 50 ? { right: `${100 - position}%` } : { left: `${position}%` };
  return (
    <div className="probability-indicator">
      <div className="probability-head">
        <span className="probability-label">
          Estimated fraud probability
          <span className="field-hint">
            Model estimate <InfoHint text="Estimated by the model; not a calibrated or guaranteed chance of fraud." />
          </span>
        </span>
        <strong className={`probability-value ${flagged ? "text-fail" : "text-pass"}`}>{value}</strong>
      </div>
      <div
        className="probability-track"
        role="img"
        aria-label={`Estimated fraud probability ${value}; classification threshold ${formatProbability(threshold)}`}
      >
        <div className={`probability-fill${flagged ? " flagged" : ""}`} style={{ width: `${clampPercent(probability)}%` }} />
        <div className="probability-marker" style={{ left: `${position}%` }} />
      </div>
      <div className="probability-scale">
        <span className="probability-threshold" style={labelStyle}>
          Threshold {thresholdText} <InfoHint text={thresholdRule} />
        </span>
      </div>
    </div>
  );
}
