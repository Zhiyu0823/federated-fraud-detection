import { useMemo } from "react";
import SortableTable from "./SortableTable";
import StatusBadge from "./StatusBadge";
import { formatInstitution, formatTimestamp, humanize } from "../formatters";

const COLUMNS = [
  {
    key: "timestamp",
    label: "Timestamp (MYT)",
    // Raw ISO value stays available on hover; sorting uses it too.
    render: (v) => <span title={v}>{formatTimestamp(v)}</span>,
  },
  { key: "round", label: "Round" },
  { key: "client_label", label: "Client" },
  { key: "event_label", label: "Event" },
  { key: "payload_label", label: "Payload type" },
  {
    key: "raw_records_shared",
    label: "Raw records shared",
    render: (v, row) =>
      row.result === "Rejected" ? (
        <span className="badge neutral">Not accepted</span>
      ) : (
        <span className={`badge ${v ? "fail" : "pass"}`}>{v ? "Yes" : "No (0 records)"}</span>
      ),
  },
  {
    key: "payload_check",
    label: "Payload check",
    render: (v) =>
      v === null || v === undefined ? (
        <span className="muted">not logged</span>
      ) : String(v).startsWith("PASS") ? (
        <span className="badge pass">{v === "PASS" ? "Passed" : "Passed (masked)"}</span>
      ) : (
        <span className="badge fail" title={v}>Rejected</span>
      ),
  },
  { key: "result", label: "Result", render: (v) => <StatusBadge status={v} /> },
];

export default function CommunicationLogTable({ events }) {
  // Display labels are derived here so filtering matches what is shown;
  // the logged values themselves are unchanged.
  const rows = useMemo(
    () =>
      events.map((event) => ({
        ...event,
        client_label: formatInstitution(event.client_id),
        event_label: humanize(event.event_type),
        payload_label: humanize(event.payload_type),
      })),
    [events],
  );

  return (
    <SortableTable
      columns={COLUMNS}
      rows={rows}
      filterKeys={["client_label", "event_label", "result"]}
      emptyText="No communication events recorded."
    />
  );
}
