// Display helpers shared by the prediction views.

// "2026-10-17T09:01:26.727201+00:00" -> "17 Oct 2026, 09:01 UTC".
export function formatUtc(iso) {
  const date = new Date(iso);
  if (!iso || Number.isNaN(date.getTime())) return iso ?? "—";
  const day = date.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  const time = date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "UTC" });
  return `${day}, ${time} UTC`;
}

export const PRIORITY_TONE = { Highest: "fail", High: "warn", Medium: "neutral", Normal: "pass" };

// "≈ 84.43%" plus the exact decision rule for a tooltip.
export function thresholdDisplay(probability, logOdds) {
  const hasLogOdds = logOdds !== null && logOdds !== undefined;
  return {
    text: `${hasLogOdds ? "≈ " : "≥ "}${formatProbability(probability)}`,
    rule: hasLogOdds ? `Decision rule: log-odds ≥ ${logOdds.toFixed(3)}` : `Decision rule: probability ≥ ${probability}`,
  };
}

// Confusion-matrix outcome badge colour (fraud = positive class).
export const OUTCOME_TONE = {
  "True Positive": "pass",
  "True Negative": "pass",
  "False Positive": "warn",
  "False Negative": "fail",
};

// Fraud probability as a percentage, used wherever one is shown. predict_proba
// can round to exactly 0 or 1; show the bounds instead so a probability never
// reads as an absolute certainty.
export function formatProbability(value) {
  if (value >= 0.9999) return "> 99.99%";
  if (value < 0.0001) return "< 0.01%";
  return `${(value * 100).toFixed(2)}%`;
}

// The dataset's time column (role "time" in config/config.py) holds seconds
// elapsed since the first transaction in the dataset, not a calendar timestamp.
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

// "bank_a" -> "Bank A". Other IDs fall back to sentence case.
export function formatInstitution(id) {
  if (id === null || id === undefined || id === "") return "—";
  const match = /^bank_([a-z])$/i.exec(String(id));
  return match ? `Bank ${match[1].toUpperCase()}` : humanize(id);
}

// Internal codes for display only: "MODEL_UPDATE_SENT" -> "Model update sent",
// "aggregate_metrics" -> "Aggregate metrics". Stored values stay unchanged.
export function humanize(code) {
  if (code === null || code === undefined || code === "") return "—";
  const text = String(code).replace(/_/g, " ").toLowerCase();
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// Log timestamps are stored as UTC ISO strings; show them in Malaysia time.
const TIMESTAMP_FORMAT = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kuala_Lumpur",
  day: "2-digit",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});

export function formatTimestamp(iso) {
  const date = new Date(iso);
  if (!iso || Number.isNaN(date.getTime())) return iso ?? "—";
  const parts = Object.fromEntries(TIMESTAMP_FORMAT.formatToParts(date).map((p) => [p.type, p.value]));
  return `${parts.day} ${parts.month} ${parts.year}, ${parts.hour}:${parts.minute}:${parts.second}`;
}

export function formatSigned(value, digits = 2) {
  const text = Math.abs(value).toFixed(digits);
  return value >= 0 ? `+${text}` : `−${text}`;
}
