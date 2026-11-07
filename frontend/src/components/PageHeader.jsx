export default function PageHeader({ title, meta, description }) {
  return (
    <div className="page-header">
      <h2>{title}</h2>
      {meta && <p className="page-meta">{meta}</p>}
      {description && <p>{description}</p>}
    </div>
  );
}
