import { useMemo } from "react";
import SortableTable from "./SortableTable";
import StatusBadge from "./StatusBadge";
import { formatInstitution, formatTimestamp, humanize } from "../formatters";

const FINAL_MODEL_EVENTS = new Set(["MODEL_REGISTERED", "REPRODUCIBILITY_CHECK"]);

// Display names that differ from the logged event type. MODEL_EVALUATED rows
// are round-level, in-sample training telemetry: they play no part in model
// selection (validation PR-AUC) or the official evaluation.
const EVENT_LABELS = { MODEL_EVALUATED: "Training telemetry recorded" };

const COLUMNS = [
  {
    key: "timestamp",
    label: "Timestamp (MYT)",
    // Raw ISO value stays available on hover; sorting uses it too.
    render: (v) => <span title={v}>{formatTimestamp(v)}</span>,
  },
  { key: "event_label", label: "Event" },
  { key: "round", label: "Round", render: (v) => (v === null || v === undefined ? "—" : v) },
  { key: "client_label", label: "Client" },
  { key: "model_version", label: "Model version", render: (v) => v ?? "—" },
  {
    key: "details",
    label: "Details",
    render: (v, row) => (
      <span className="audit-details" title={row.source === "model registry" ? "Source: model registry" : undefined}>
        {row.status && <StatusBadge status={row.status} />}
        <span>{v ?? "—"}</span>
      </span>
    ),
  },
];

export default function AuditLogTable({ events }) {
  // Display labels are derived here so filtering matches what is shown;
  // the logged values themselves are unchanged.
  const rows = useMemo(
    () =>
      events.map((event) => ({
        ...event,
        event_label: EVENT_LABELS[event.event_type] ?? humanize(event.event_type),
        // Events without a bank are recorded by the central server.
        client_label: event.client ? formatInstitution(event.client) : "Server",
      })),
    [events],
  );

  return (
    <SortableTable
      columns={COLUMNS}
      rows={rows}
      filterKeys={["event_label", "client_label", "model_version", "details"]}
      rowClassName={(row) => (FINAL_MODEL_EVENTS.has(row.event_type) ? "highlight" : "")}
      emptyText="No audit events recorded."
    />
  );
}
