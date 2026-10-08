import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import FederatedRoundChart from "../components/FederatedRoundChart";
import StateView from "../components/StateView";
import StatusPill from "../components/StatusPill";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

async function loadTraining() {
  const [config, history] = await Promise.all([api.trainingConfig(), api.federatedHistory()]);
  return { config, history };
}

export default function Training() {
  const { data, error, loading } = useApi(loadTraining);

  const rounds = data?.history.rounds ?? [];
  const latest = rounds[rounds.length - 1];

  return (
    <div>
      <PageHeader
        title="Model Training"
        description="Configuration and round-by-round history of the federated run. Each round, the three banks train locally and the server averages their model parameters."
      />
      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <>
            <div className="grid cols-4">
              <MetricCard label="Algorithm" value="SGD" hint={data.config.algorithm} />
              <MetricCard label="Federated rounds" value={data.config.federated_rounds} />
              <MetricCard label="Clients" value={data.config.number_of_clients} hint={`Partition: ${data.config.partition_mode.toUpperCase()}`} />
              <MetricCard label="Random seed" value={data.config.random_seed} />
            </div>
            <div className="grid cols-4">
              <MetricCard label="Learning rate (eta0)" value={data.config.hyperparameters.eta0} />
              <MetricCard label="Regularisation (alpha)" value={data.config.hyperparameters.alpha} />
              <MetricCard label="Monitor threshold" value={data.config.monitor_threshold} hint="Per-round monitoring only" />
              <MetricCard label="Class weighting" value="Dampened" hint={data.config.class_weight_method} />
            </div>

            <div className="panel">
              <h3>Round-by-round performance</h3>
              {rounds.length === 0 ? (
                <p className="muted">No federated rounds recorded yet.</p>
              ) : (
                <FederatedRoundChart rounds={rounds} />
              )}
            </div>

            {latest && (
              <div className="panel">
                <div className="panel-head">
                  <h3>Latest round ({latest.Round}) – monitoring only</h3>
                  <StatusPill tone="warn">Training monitor</StatusPill>
                </div>
                <ul className="callout-list">
                  <li>
                    <strong>Not used for final evaluation.</strong> Measured on each bank's local
                    holdout at the fixed threshold of {data.config.monitor_threshold}.
                  </li>
                  <li>
                    <strong>Official final result → Model Comparison page</strong> (threshold chosen
                    on validation, scored on the common test set).
                  </li>
                </ul>
                <div className="bank-stat"><span>F1-score</span><strong>{latest["F1-score"]}</strong></div>
                <div className="bank-stat"><span>False-positive rate</span><strong>{latest["False Positive Rate"]}</strong></div>
                <div className="bank-stat"><span>Loss</span><strong>{latest.Loss}</strong></div>
              </div>
            )}
          </>
        )}
      </StateView>
    </div>
  );
}
