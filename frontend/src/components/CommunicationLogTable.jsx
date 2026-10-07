import SortableTable from "./SortableTable";
import StatusBadge from "./StatusBadge";

const COLUMNS = [
  { key: "timestamp", label: "Timestamp" },
  { key: "round", label: "Round" },
  { key: "client_id", label: "Client" },
  { key: "event_type", label: "Event" },
  { key: "payload_type", label: "Payload type" },
  { key: "raw_records_shared", label: "Raw records shared", render: (v) => String(v) },
  { key: "result", label: "Result", render: (v) => <StatusBadge status={v} /> },
];

export default function CommunicationLogTable({ events }) {
  return (
    <SortableTable
      columns={COLUMNS}
      rows={events}
      filterKeys={["client_id", "event_type"]}
      emptyText="No communication events recorded."
    />
  );
}
