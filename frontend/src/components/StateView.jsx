export default function StateView({ loading, error, empty, emptyText = "No data available yet.", children }) {
  if (loading) return <div className="state">Loading...</div>;
  if (error) {
    return (
      <div className="panel state error">
        <strong>Could not load this section.</strong>
        <div style={{ marginTop: 6 }}>{error.message}</div>
      </div>
    );
  }
  if (empty) return <div className="state">{emptyText}</div>;
  return children;
}
