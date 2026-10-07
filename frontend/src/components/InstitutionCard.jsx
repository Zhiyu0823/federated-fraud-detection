export default function InstitutionCard({ name, stats }) {
  return (
    <div className="panel">
      <h3>{name.replace("bank_", "Bank ").toUpperCase()}</h3>
      <div className="bank-stat"><span>Records</span><strong>{stats.records.toLocaleString()}</strong></div>
      <div className="bank-stat"><span>Fraud records</span><strong>{stats.fraud_records.toLocaleString()}</strong></div>
      <div className="bank-stat"><span>Legitimate records</span><strong>{stats.legitimate_records.toLocaleString()}</strong></div>
      <div className="bank-stat"><span>Fraud percentage</span><strong>{stats.fraud_percentage}%</strong></div>
      <div className="bank-stat"><span>Share of training data</span><strong>{stats.share_of_training_data}%</strong></div>
    </div>
  );
}
