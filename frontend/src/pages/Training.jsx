import { useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import Section from "../components/Section";
import ValidationCurveChart from "../components/ValidationCurveChart";
import { api } from "../services/api";
import { useSections } from "../services/useSections";

const LOADERS = { config: api.trainingConfig, curves: api.trainingCurves, anomaly: api.evaluationAnomaly };

function AutoencoderCurve({ data }) {
  if (!data.monitor_curve) {
    return <p className="muted">The federated autoencoder is not deployed, so no deployed training curve is shown (see Anomalies).</p>;
  }
  return (
    <>
      <div className="panel-head">
        <h3>Federated autoencoder · monitor loss</h3>
        <div className="chip-row inline panel-head-actions"><span className="badge warn">Post-hoc design change</span></div>
      </div>
      <p className="muted chart-caption">
        Pooled reconstruction loss on the banks&apos; unlabelled 20% monitor rows after every round (official IID partition, seed 42).
        Each bank reports only its loss sum and row count; the dashed line marks the selected round. No labels are used.
      </p>
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data.monitor_curve} margin={{ top: 10, right: 24, left: 10, bottom: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" />
          <XAxis dataKey="round" tick={{ fontSize: 11 }} label={{ value: "Round", position: "insideBottom", offset: -12, style: { fontSize: 12 } }} />
          <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} tickFormatter={(v) => v.toFixed(3)} />
          <Tooltip formatter={(v) => v.toFixed(4)} />
          <Line type="monotone" dataKey="pooled_monitor_loss" name="Monitor loss" stroke="#2f5578" dot={false} isAnimationActive={false} />
          {data.deployed_selected_round && <ReferenceLine x={data.deployed_selected_round} stroke="#B54708" strokeDasharray="5 3" />}
        </LineChart>
      </ResponsiveContainer>
    </>
  );
}

function ConfigCards({ config }) {
  return (
    <>
      <div className="grid cols-4">
        <MetricCard label="Algorithm" value="SGD" hint={config.algorithm} />
        <MetricCard label="Rounds (maximum)" value={config.federated_rounds} hint="One local pass per round" />
        <MetricCard label="Clients" value={config.number_of_clients} hint="Simulated banks" />
        <MetricCard label="Learning rate (eta0)" value={config.hyperparameters.eta0} hint={`${config.hyperparameters.learning_rate}, chosen on validation`} />
      </div>
      <div className="grid cols-4">
        <MetricCard label="Regularisation (alpha)" value={config.hyperparameters.alpha} />
        <MetricCard label="Class weighting" value="Dampened" hint={config.class_weight_method} />
        <MetricCard label="Round selection" value="Best validation PR-AUC" hint="Every round is checkpointed" />
        <MetricCard label="Threshold" value="Validation F1-optimal" hint="On the log-odds precision-recall curve" />
      </div>
    </>
  );
}

function Curves({ data }) {
  const [selected, setSelected] = useState(data.scenarios.find((s) => s.role === "primary")?.key ?? data.scenarios[0].key);
  const scenario = data.scenarios.find((s) => s.key === selected);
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
        {data.metric} after every round, mean ± 1 SD over seeds {data.seeds.join(", ")}. Dashed lines mark the round each seed's
        final model was taken from (best validation PR-AUC); the test set plays no part in this choice.
      </p>
      <ValidationCurveChart scenario={scenario} />
    </>
  );
}

export default function Training() {
  const { loading, sections } = useSections(LOADERS);
  return (
    <div>
      <PageHeader
        title="Model Training"
        description="Each round, every bank trains one pass on its own data and the server averages the parameters (FedAvg). Every round's global model is saved; the final model is the round with the best validation PR-AUC, then its threshold is chosen on validation and the test set is scored once."
      />
      <Section section={sections.config} loading={loading} title="Training configuration" className="plain">
        {(config) => <ConfigCards config={config} />}
      </Section>
      <Section section={sections.curves} loading={loading} title="Validation curves">{(data) => <Curves data={data} />}</Section>
      <Section section={sections.anomaly} loading={loading} title="Federated autoencoder curve">{(data) => <AutoencoderCurve data={data} />}</Section>
      <div className="panel">
        <h3>Same protocol for every model</h3>
        <ul className="explanation-notes">
          <li>Local, Centralized and Federated SGD start from the same parameters, use all of their training data, make one pass per epoch/round in the same shuffled order, and keep their best validation epoch/round.</li>
          <li>Per-round metrics reported by the banks are in-sample training telemetry only; they are not used for selection or reported as results.</li>
          <li>Official results are on the Overview and Model Comparison pages (non-IID primary, IID baseline, mean ± SD over 3 seeds).</li>
        </ul>
      </div>
    </div>
  );
}
