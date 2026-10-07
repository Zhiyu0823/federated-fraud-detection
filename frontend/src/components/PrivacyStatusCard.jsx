import StatusBadge from "./StatusBadge";

export default function PrivacyStatusCard({ privacy }) {
  const items = [
    ["Total communication events", privacy.total_communication_events],
    ["Federated rounds", privacy.federated_rounds],
    ["Participating institutions", privacy.participating_institutions.join(", ")],
    ["Payload types", privacy.payload_types.join(", ")],
    ["Model parameter count", privacy.model_parameter_count],
    ["Raw transaction records transmitted", privacy.raw_records_transmitted],
  ];

  return (
    <div className="panel">
      <h3>Privacy validation</h3>
      {items.map(([label, value]) => (
        <div className="bank-stat" key={label}>
          <span>{label}</span>
          <strong>{value}</strong>
        </div>
      ))}
      <div className="bank-stat">
        <span>Privacy validation status</span>
        <StatusBadge status={privacy.privacy_validation_status} />
      </div>
    </div>
  );
}
