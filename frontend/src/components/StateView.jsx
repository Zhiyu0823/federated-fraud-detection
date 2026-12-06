import ErrorBanner from "./ErrorBanner";

export default function StateView({ loading, error, empty, emptyText = "No data available yet.", children }) {
  if (loading) return <div className="state">Loading...</div>;
  if (error) return <ErrorBanner error={error} title="Could not load this section." />;
  if (empty) return <div className="state">{emptyText}</div>;
  return children;
}
