import { useMemo, useState } from "react";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import SortableTable from "../components/SortableTable";
import ConvergenceChart from "../components/ConvergenceChart";
import StateView from "../components/StateView";
import StatusBadge from "../components/StatusBadge";
import ScenarioLocalFederated from "../components/ScenarioLocalFederated";
import { api } from "../services/api";
import { useApi } from "../services/useApi";
import { SCENARIO_STYLE } from "../scenarioStyle";

const MODES = Object.keys(SCENARIO_STYLE);
const NON_IID_MODES = MODES.filter((m) => m !== "iid");

const TABS = [
  { id: "local_fed", label: "Local vs Federated" },
  { id: "iid", label: "IID baseline" },
  { id: "non_iid", label: "Non-IID" },
];

async function loadScenarios() {
  const [comparison, convergence, ...details] = await Promise.all([
    api.scenarios(),
    api.scenarioConvergence(),
    ...MODES.map((mode) => api.scenarioDetail(mode)),
  ]);
  return {
    comparison: comparison.scenarios,
    convergence: convergence.rounds,
    details: Object.fromEntries(MODES.map((mode, i) => [mode, details[i].summary])),
  };
}

const pct = (value) => `${(value * 100).toFixed(2)}%`;
const signed = (value) => (value >= 0 ? `+${value.toFixed(3)}` : value.toFixed(3));

function InstitutionTable({ summary }) {
  const rows = Object.entries(summary.institutions).map(([bank, s]) => ({
    bank: bank.replace("bank_", "Bank ").toUpperCase(),
    records: s.records.toLocaleString(),
    fraud: s.fraud_records,
    rate: `${s.fraud_rate_percent}%`,
    median: s.amount_statistics?.median ?? "—",
    mean: s.amount_statistics?.mean ?? "—",
  }));
  return (
    <table className="feature-table">
      <thead>
        <tr>
          <th>Institution</th>
          <th>Records</th>
          <th>Fraud</th>
          <th>Fraud rate</th>
          <th>Amount median</th>
          <th>Amount mean</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.bank}>
            <td>{r.bank}</td>
            <td>{r.records}</td>
            <td>{r.fraud}</td>
            <td>{r.rate}</td>
            <td>{r.median}</td>
            <td>{r.mean}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ScenarioCards({ modes, details }) {
  return (
    <div className="grid cols-2">
      {modes.map((mode) => {
        const detail = details[mode];
        const style = SCENARIO_STYLE[mode];
        const checks = detail.verification ?? [];
        return (
          <div className="panel" key={mode}>
            <div className="scenario-head">
              <span className="scenario-swatch" style={{ background: style.color }} />
              <h3>{style.label}</h3>
              {checks.length > 0 && <StatusBadge status={checks.every((c) => c.pass) ? "PASS" : "FAIL"} />}
            </div>
            <p className="muted">{style.definition}</p>
            <InstitutionTable summary={detail} />
            <p className="muted feature-note">
              Rounds: {detail.rounds_completed} · Clients: {detail.training_configuration.clients} · Seed: {detail.random_seed}
            </p>
          </div>
        );
      })}
    </div>
  );
}

export default function Scenarios() {
  const { data, error, loading } = useApi(loadScenarios);
  const [tab, setTab] = useState("local_fed");

  const summary = useMemo(() => {
    if (!data) return null;
    const iid = data.comparison.find((r) => r.mode === "iid");
    const nonIid = data.comparison.filter((r) => r.mode !== "iid");
    const worst = nonIid.reduce((a, b) => (b["F1-score"] < a["F1-score"] ? b : a));
    const biggestPrDrop = nonIid.reduce((a, b) => (b["delta_PR-AUC_vs_iid"] < a["delta_PR-AUC_vs_iid"] ? b : a));
    return { iid, nonIid, worst, biggestPrDrop };
  }, [data]);

  const columns = [
    { key: "scenario", label: "Scenario" },
    { key: "F1-score", label: "F1" },
    { key: "delta_F1-score_vs_iid", label: "Δ F1", render: (v) => (v === 0 ? "—" : signed(v)) },
    { key: "Precision", label: "Precision" },
    { key: "delta_Precision_vs_iid", label: "Δ Precision", render: (v) => (v === 0 ? "—" : signed(v)) },
    { key: "Recall", label: "Recall" },
    { key: "False Positive Rate", label: "FPR", render: (v) => pct(v) },
    { key: "ROC-AUC", label: "ROC-AUC" },
    { key: "PR-AUC", label: "PR-AUC" },
    { key: "delta_PR-AUC_vs_iid", label: "Δ PR-AUC", render: (v) => (v === 0 ? "—" : signed(v)) },
    { key: "TP", label: "TP" },
    { key: "FP", label: "FP" },
    { key: "FN", label: "FN" },
  ];

  return (
    <div>
      <div className="page-top">
        <PageHeader
          title="Federated Performance Under IID and Non-IID Conditions"
          description="Non-IID scenarios are the primary evaluation: banks differ in data volume, fraud prevalence and transaction value. IID is the controlled baseline. Local vs Federated compares each bank's own model with the federated model on that bank's customers (3 seeds); the IID and Non-IID tabs show the scenario definitions and single-seed federated runs."
        />
        <div className="segmented" role="tablist">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              className={`segment${tab === t.id ? " active" : ""}`}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {tab === "local_fed" && <ScenarioLocalFederated />}

      {tab !== "local_fed" && (
      <StateView loading={loading} error={error} empty={!data} emptyText="Scenario results have not been generated yet.">
        {data && summary && tab === "iid" && (
          <>
            <div className="grid cols-4">
              <MetricCard primary label="F1-score" value={summary.iid["F1-score"]} hint="Benchmark 0.60" />
              <MetricCard primary label="Precision" value={summary.iid.Precision} hint="Share of alerts that are fraud" />
              <MetricCard primary label="Recall" value={summary.iid.Recall} hint="Share of fraud detected" />
              <MetricCard primary label="False-positive rate" value={pct(summary.iid["False Positive Rate"])} hint="Share of legitimate flagged" />
            </div>

            <div className="panel">
              <h3>Round-by-round convergence (IID)</h3>
              <p className="muted chart-caption">Validation F1 per round, each round at its own validation-selected threshold. Shows learning dynamics, not the official test score.</p>
              <ConvergenceChart rounds={data.convergence.filter((r) => r.mode === "iid")} />
            </div>

            <h3 className="section-title">Controlled baseline</h3>
            <ScenarioCards modes={["iid"]} details={data.details} />
          </>
        )}

        {data && summary && tab === "non_iid" && (
          <>
            <div className="grid cols-4">
              <MetricCard primary label="IID baseline F1" value={summary.iid["F1-score"]} hint="Reference for all comparisons" />
              <MetricCard
                primary
                label="Worst non-IID F1"
                value={summary.worst["F1-score"]}
                hint={SCENARIO_STYLE[summary.worst.mode].label}
              />
              <MetricCard
                primary
                label="Largest PR-AUC drop"
                value={signed(summary.biggestPrDrop["delta_PR-AUC_vs_iid"])}
                hint={SCENARIO_STYLE[summary.biggestPrDrop.mode].label}
              />
              <MetricCard
                primary
                label="Non-IID FPR range"
                value={`${pct(Math.min(...summary.nonIid.map((r) => r["False Positive Rate"])))} – ${pct(Math.max(...summary.nonIid.map((r) => r["False Positive Rate"])))}`}
                hint="Across the four non-IID scenarios"
              />
            </div>

            <div className="panel">
              <h3>Final performance compared with the IID baseline</h3>
              <SortableTable
                columns={columns}
                rows={data.comparison}
                rowClassName={(row) => (row.mode === "iid" ? "highlight" : "")}
                emptyText="No scenario results."
              />
              <p className="muted">Δ values are relative to the IID baseline. Positive means better than IID; negative means worse. Thresholds were chosen on validation data only.</p>
            </div>

            <div className="panel">
              <h3>Round-by-round convergence (IID reference and non-IID scenarios)</h3>
              <p className="muted chart-caption">Validation F1 per round, each round at its own validation-selected threshold (single-seed run).</p>
              <ConvergenceChart rounds={data.convergence} />
            </div>

            <h3 className="section-title">Non-IID scenario definitions and verification</h3>
            <ScenarioCards modes={NON_IID_MODES} details={data.details} />
          </>
        )}
      </StateView>
      )}
    </div>
  );
}
