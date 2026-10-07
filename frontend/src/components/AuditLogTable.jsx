import SortableTable from "./SortableTable";

const COLUMNS = [
  { key: "timestamp", label: "Timestamp" },
  { key: "event_type", label: "Event" },
  { key: "round", label: "Round" },
  { key: "model_version", label: "Model version" },
  { key: "details", label: "Details" },
];

export default function AuditLogTable({ events }) {
  return (
    <SortableTable
      columns={COLUMNS}
      rows={events}
      filterKeys={["event_type", "details"]}
      emptyText="No audit events recorded."
    />
  );
}
