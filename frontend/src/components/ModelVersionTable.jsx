import SortableTable from "./SortableTable";
import StatusBadge from "./StatusBadge";

const COLUMNS = [
  { key: "version", label: "Version" },
  { key: "status", label: "Status", render: (v) => <StatusBadge status={v} /> },
  { key: "training_date", label: "Training date" },
  { key: "algorithm", label: "Algorithm" },
  { key: "num_clients", label: "Clients" },
  { key: "federated_rounds", label: "Rounds" },
  { key: "f1_score", label: "F1-score" },
  { key: "false_positive_rate", label: "FPR" },
  { key: "roc_auc", label: "ROC-AUC" },
  { key: "description", label: "Description" },
];

export default function ModelVersionTable({ versions }) {
  return (
    <SortableTable
      columns={COLUMNS}
      rows={versions}
      rowClassName={(row) => (row.status === "Final" ? "highlight" : "")}
      emptyText="No model versions registered yet."
    />
  );
}
