// Formatting for the evaluation pages. Values arrive as { mean, sd, n }
// summaries over seeds (src/api/evaluation_routes.py); nothing is computed
// from rounded display values here.

export const FED_COLOR = "#2f5578";
export const LOCAL_COLOR = "#c2620a";
// Opacity of chart rows other than the selected scenario: visibly secondary,
// still readable.
export const FADED = 0.55;

const MINUS = "−";

export function num(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const text = Math.abs(value).toFixed(digits);
  return value < 0 ? `${MINUS}${text}` : text;
}

export function signed(value, digits = 3) {
  if (value === null || value === undefined) return "—";
  return value >= 0 ? `+${Math.abs(value).toFixed(digits)}` : `${MINUS}${Math.abs(value).toFixed(digits)}`;
}

export function pct(value, digits = 1, withSign = true) {
  if (value === null || value === undefined) return "n/a";
  const text = `${Math.abs(value).toFixed(digits)}%`;
  if (value < 0) return `${MINUS}${text}`;
  return withSign && value > 0 ? `+${text}` : text;
}

export function ms(summary, digits = 3) {
  if (!summary || summary.mean === null || summary.mean === undefined) return "n/a";
  return `${num(summary.mean, digits)} ± ${Math.abs(summary.sd ?? 0).toFixed(digits)}`;
}

export function msPct(summary, digits = 1) {
  if (!summary || summary.mean === null || summary.mean === undefined) return "n/a";
  return `${pct(summary.mean, digits)} ± ${Math.abs(summary.sd ?? 0).toFixed(digits)}%`;
}

export function range(values, format) {
  const finite = values.filter((v) => v !== null && v !== undefined && Number.isFinite(v));
  if (!finite.length) return "n/a";
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  return lo === hi ? format(lo) : `${format(lo)} to ${format(hi)}`;
}

// "Per seed (42 / 43 / 44): −23.1% / −7.1% / +23.1%", seeds taken from the data.
export function perSeed(perSeedList) {
  const seeds = perSeedList.map((p) => p.seed).join(" / ");
  const values = perSeedList.map((p) => (p.value === null ? "n/a" : pct(p.value, 1))).join(" / ");
  return `Per seed (${seeds}): ${values}`;
}

export const BANKS = ["bank_a", "bank_b", "bank_c"];

export function bankName(id) {
  const match = /^bank_([a-z])$/i.exec(String(id));
  return match ? `Bank ${match[1].toUpperCase()}` : id;
}

// "V1–V28 are anonymised PCA components": the anonymised feature groups of
// the configured schema (/dataset/schema), or "" when there are none.
export function anonymisedSentence(schema) {
  const groups = schema?.groups.filter((g) => g.anonymised) ?? [];
  if (!groups.length) return "";
  const columns = groups.reduce((sum, g) => sum + g.column_count, 0);
  const describe = (g) => g.description.charAt(0).toLowerCase() + g.description.slice(1);
  return `${groups.map((g) => g.label).join(", ")} ${columns > 1 ? "are" : "is"} ${groups.map(describe).join("; ")}`;
}

// One line describing the anomaly detector that scored a bank's transactions.
export function detectorLine(detector) {
  if (!detector) return "—";
  if (detector.kind === "local_if") {
    return `Isolation Forest trained locally at ${bankName(detector.model_bank)}; no data or model shared`;
  }
  return `${detector.name} · ${detector.training}`;
}

// Bootstrap evidence for Federated - Local: which side the 95% CI favours.
export function ciLabel(ci) {
  if (!ci || !ci.seeds) return { text: "n/a", tone: "neutral" };
  if (ci.favours_local > 0) return { text: `Favours local · ${ci.favours_local}/${ci.seeds} runs`, tone: ci.favours_local >= 2 ? "fail" : "warn" };
  if (ci.favours_federated > 0) return { text: `Favours federated · ${ci.favours_federated}/${ci.seeds} runs`, tone: "pass" };
  return { text: `Includes 0 · ${ci.includes_zero}/${ci.seeds} runs`, tone: "neutral" };
}

export const VERDICT_TONE = {
  "Significant gain": "pass",
  Gain: "pass",
  "Gain, more alarms": "warn",
  "Not significant": "neutral",
  "No material gain": "neutral",
};

export const MATCHED_TONE = { "No consistent difference": "neutral", "Detection–alert trade-off": "warn", "Higher FPR persists": "fail" };
