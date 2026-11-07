import { useState } from "react";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import Section from "../components/Section";
import ValidationCurveChart from "../components/ValidationCurveChart";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { BANKS, bankName } from "../evaluationFormat";

const LOADERS = { config: api.trainingConfig, curves: api.trainingCurves };

// Readable names for configuration values; the exact identifier stays in
// System Information.
const CLASS_WEIGHTING = { sqrt_dampened_balanced: "Square-root balanced weighting" };

const PROTOCOL = [
  { label: "Local training", value: "1 pass / round", detail: "Each institution trains once per federated round" },
  { label: "Checkpoint selection", value: "Best validation PR-AUC", detail: "Selected using validation data" },
  { label: "Test isolation", value: "Held-out test set", detail: "Not used for model or threshold selection" },
  { label: "Traceability", value: "All rounds checkpointed", detail: "Checkpoints retained for audit and comparison" },
];

function capitalise(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// "Banks A, B and C".
function institutionNames() {
  const letters = BANKS.map((b) => bankName(b).replace("Bank ", ""));
  return `Banks ${letters.slice(0, -1).join(", ")} and ${letters.at(-1)}`;
}

// One y-axis for every scenario tab, so switching tabs never changes the scale.
function sharedDomain(scenarios) {
  const values = scenarios.flatMap((s) => s.rounds.flatMap((r) => [r.pr_auc.mean - r.pr_auc.sd, r.pr_auc.mean + r.pr_auc.sd]));
  return [Math.floor(Math.min(...values) * 50) / 50, Math.ceil(Math.max(...values) * 50) / 50];
}

function ConfigCards({ config }) {
  return (
    <>
      <div className="grid cols-4">
        <MetricCard label="Algorithm" value="SGD" hint={`SGDClassifier · ${config.hyperparameters.loss.replace("_", "-")}`} />
        <MetricCard label="Maximum rounds" value={config.federated_rounds} hint="One local pass per round" />
        <MetricCard label="Participating institutions" value={config.number_of_clients} hint={institutionNames()} />
        {/* η₀ and α were picked by validation PR-AUC from a fixed grid (src/models/tune_sgd.py). */}
        <MetricCard label="Learning rate (η₀)" value={config.hyperparameters.eta0}
          hint={`${capitalise(config.hyperparameters.learning_rate)}, chosen on validation`} />
      </div>
      <div className="grid cols-4">
        <MetricCard label="Regularisation (α)" value={config.hyperparameters.alpha} hint="L2, chosen on validation" />
        <MetricCard label="Class weighting" value="Dampened" hint={CLASS_WEIGHTING[config.class_weight_method] ?? config.class_weight_method} />
        <MetricCard label="Checkpoint selection" value="Best validation PR-AUC" hint="Every round is checkpointed" />
        <MetricCard label="Threshold selection" value="F1-optimal on validation" hint="Selected from the precision-recall curve" />
      </div>
    </>
  );
}

function Curves({ data }) {
  const [selected, setSelected] = useState(data.scenarios.find((s) => s.role === "primary")?.key ?? data.scenarios[0].key);
  const scenario = data.scenarios.find((s) => s.key === selected);
  const metric = data.metric.charAt(0).toUpperCase() + data.metric.slice(1);
  return (
    <>
      <h3>Validation curve by scenario</h3>
      <div className="scenario-pills" role="group" aria-label="Scenario">
        {data.scenarios.map((s) => (
          <button key={s.key} type="button" className={`scenario-pill${selected === s.key ? " active" : ""}`}
            aria-pressed={selected === s.key} onClick={() => setSelected(s.key)}>
            {s.label}{s.role === "baseline" && <span className="pill-note"> (baseline)</span>}
          </button>
        ))}
      </div>
      <p className="muted chart-caption">
        {metric} by round · mean ± 1 SD across {data.seeds.length} runs. Dashed markers indicate the selected checkpoint for
        each run.{" "}
        <span className="info-hint" title="Checkpoints are selected using validation data only." aria-label="Checkpoints are selected using validation data only.">ⓘ</span>
      </p>
      <ValidationCurveChart scenario={scenario} domain={sharedDomain(data.scenarios)} />
    </>
  );
}

export default function Training() {
  const { loading, sections } = useSections(LOADERS);
  return (
    <div>
      <PageHeader
        title="Model Training"
        description="Each institution trains locally for one pass per round, after which model parameters are aggregated using FedAvg. The checkpoint with the highest validation PR-AUC is selected for evaluation."
      />
      <Section section={sections.config} loading={loading} title="Training configuration" className="plain">
        {(config) => <ConfigCards config={config} />}
      </Section>
      <Section section={sections.curves} loading={loading} title="Validation curves">{(data) => <Curves data={data} />}</Section>
      <details className="panel metadata-section">
        <summary>Training Protocol</summary>
        <dl className="protocol-grid">
          {PROTOCOL.map((item) => (
            <div key={item.label} className="protocol-item">
              <dt>{item.label}</dt>
              <dd>
                <strong>{item.value}</strong>
                <span>{item.detail}</span>
              </dd>
            </div>
          ))}
        </dl>
      </details>
    </div>
  );
}
