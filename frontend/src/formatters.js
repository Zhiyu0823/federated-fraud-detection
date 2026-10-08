// Display helpers shared by the prediction views.

export const PRIORITY_TONE = { Critical: "fail", High: "warn", Medium: "neutral", Normal: "pass" };

// Confusion-matrix outcome badge colour (fraud = positive class).
export const OUTCOME_TONE = {
  "True Positive": "pass",
  "True Negative": "pass",
  "False Positive": "warn",
  "False Negative": "fail",
};

// predict_proba can round to exactly 0 or 1; show the bounds instead so a
// probability never reads as an absolute certainty.
export function formatProbability(value) {
  if (value >= 0.9999) return "> 0.9999";
  if (value < 0.0001) return "< 0.0001";
  return value.toFixed(4);
}

// Dataset 1 "Time" is seconds elapsed since the first transaction in the
// dataset, not a calendar timestamp.
export function formatElapsed(seconds) {
  const day = Math.floor(seconds / 86400) + 1;
  const secondsInDay = seconds % 86400;
  const hours = String(Math.floor(secondsInDay / 3600)).padStart(2, "0");
  const minutes = String(Math.floor((secondsInDay % 3600) / 60)).padStart(2, "0");
  return `Day ${day}, ${hours}:${minutes}`;
}

export function formatAmount(value) {
  return value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

export function formatSigned(value, digits = 2) {
  const text = Math.abs(value).toFixed(digits);
  return value >= 0 ? `+${text}` : `−${text}`;
}
