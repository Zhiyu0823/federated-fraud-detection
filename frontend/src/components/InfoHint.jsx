// Small ⓘ marker whose text appears on hover or keyboard focus.
export default function InfoHint({ text }) {
  return <span className="info-hint" title={text} aria-label={text} tabIndex={0}>ⓘ</span>;
}
