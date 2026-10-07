export default function MetricCard({ label, value, hint, primary = false, compact = false }) {
  const variant = primary ? " primary" : compact ? " compact" : "";
  return (
    <div className={`panel metric-card${variant}`}>
      <div className="label">{label}</div>
      <div className="value">{value ?? "—"}</div>
      {hint && <div className="hint">{hint}</div>}
    </div>
  );
}
