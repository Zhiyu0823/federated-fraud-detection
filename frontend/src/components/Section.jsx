import ErrorBanner from "./ErrorBanner";

// One card's own loading / error state, so a missing result file only
// affects the card that needs it.
export default function Section({ section, loading, title, className = "", children }) {
  const body = loading ? (
    <p className="muted">Loading…</p>
  ) : section?.error ? (
    <ErrorBanner error={section.error} title={`Could not load ${title ? `"${title}"` : "this card"}.`} />
  ) : section?.data ? (
    children(section.data)
  ) : (
    <p className="muted">No data.</p>
  );
  return <div className={`panel ${className}`}>{body}</div>;
}
