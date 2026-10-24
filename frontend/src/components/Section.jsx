// One card's own loading / error state, so a missing result file only
// affects the card that needs it.
export default function Section({ section, loading, title, className = "", children }) {
  const body = loading ? (
    <p className="muted">Loading…</p>
  ) : section?.error ? (
    <div className="state error card-error" role="alert">
      <strong>Could not load {title ? `"${title}"` : "this card"}.</strong>
      <div>{section.error.message}</div>
    </div>
  ) : section?.data ? (
    children(section.data)
  ) : (
    <p className="muted">No data.</p>
  );
  return <div className={`panel ${className}`}>{body}</div>;
}
