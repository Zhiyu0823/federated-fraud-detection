import StatusBadge from "./StatusBadge";
import { formatInstitution, humanize } from "../formatters";

export default function PrivacyStatusCard({ privacy }) {
  const items = [
    ["Total communication events", privacy.total_communication_events],
    ["Federated rounds", privacy.federated_rounds],
    ["Participating institutions", privacy.participating_institutions.map(formatInstitution).join(", ")],
    ["Transmitted payload types", privacy.payload_types.map(humanize).join(", ")],
    // 30 feature coefficients + 1 intercept in each client's update.
    ["Model parameters per update", privacy.model_parameter_count],
    ["Raw transaction records transmitted", privacy.raw_records_transmitted],
  ];

  return (
    <div className="panel">
      <h3>Communication summary</h3>
      {items.map(([label, value]) => (
        <div className="bank-stat" key={label}>
          <span>{label}</span>
          <strong>{value}</strong>
        </div>
      ))}
      <div className="bank-stat">
        <span>Raw-record check (communication log)</span>
        <StatusBadge status={privacy.privacy_validation_status} />
      </div>
    </div>
  );
}
