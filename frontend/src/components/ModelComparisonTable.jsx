import SortableTable from "./SortableTable";

const isFinalModel = (row) => row.Model.startsWith("Federated") && row.Model.includes("(final)");

const COLUMNS = [
  {
    key: "Model",
    label: "Model",
    render: (value, row) => (
      <span className="model-cell">
        {value}
        {isFinalModel(row) && <span className="badge pass">Final selected model</span>}
      </span>
    ),
  },
  { key: "track", label: "Track" },
  { key: "Accuracy", label: "Accuracy" },
  { key: "Precision", label: "Precision" },
  { key: "Recall", label: "Recall" },
  { key: "F1-score", label: "F1-score" },
  { key: "ROC-AUC", label: "ROC-AUC" },
  { key: "PR-AUC", label: "PR-AUC" },
  { key: "False Positive Rate", label: "FPR" },
];

export default function ModelComparisonTable({ models }) {
  return (
    <SortableTable
      columns={COLUMNS}
      rows={models}
      filterKeys={["Model", "track"]}
      rowClassName={(row) => (row.Model.startsWith("Federated") ? "highlight" : "")}
      emptyText="No comparison results available."
    />
  );
}
