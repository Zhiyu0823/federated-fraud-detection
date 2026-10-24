// One bank's training partition in the selected partition scenario.
export default function InstitutionCard({ name, stats }) {
  return (
    <div className="panel institution-card">
      <h3>{name.replace("bank_", "Bank ").toUpperCase()}</h3>
      {stats.characteristics?.length > 0 && (
        <ul className="partition-traits" aria-label="Partition characteristic">
          {stats.characteristics.map((line) => <li key={line}>{line}</li>)}
        </ul>
      )}
      <div className="bank-stat"><span>Records</span><strong>{stats.records.toLocaleString()}</strong></div>
      <div className="bank-stat"><span>Share of training data</span><strong>{stats.share_percent.toFixed(2)}%</strong></div>
      <div className="bank-stat"><span>Fraud records</span><strong>{stats.fraud_records.toLocaleString()}</strong></div>
      <div className="bank-stat"><span>Legitimate records</span><strong>{stats.legitimate_records.toLocaleString()}</strong></div>
      <div className="bank-stat"><span>Fraud percentage</span><strong>{stats.fraud_rate_percent.toFixed(4)}%</strong></div>
      <div className="bank-stat"><span>Amount median (range)</span><strong>{stats.amount.median} <span className="muted">({stats.amount.min} – {stats.amount.max})</span></strong></div>
    </div>
  );
}
