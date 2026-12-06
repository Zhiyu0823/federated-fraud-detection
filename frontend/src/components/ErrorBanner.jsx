// The one error box used on every page. A lost backend connection always reads
// the same; any other error keeps the heading of the part that failed.
export default function ErrorBanner({ error, title }) {
  const heading = error.connection ? "Service temporarily unavailable" : title;
  return (
    <div className="error-banner" role="alert">
      <strong>{heading}</strong>
      <p>{error.message}</p>
    </div>
  );
}
