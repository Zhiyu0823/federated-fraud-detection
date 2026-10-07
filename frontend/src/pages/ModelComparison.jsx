import PageHeader from "../components/PageHeader";
import ModelComparisonTable from "../components/ModelComparisonTable";
import ComparisonChart from "../components/ComparisonChart";
import ObjectiveChecks from "../components/ObjectiveChecks";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

async function loadComparison() {
  const [comparison, validation] = await Promise.all([api.comparison(), api.experimentValidation()]);
  return { comparison, validation };
}

export default function ModelComparison() {
  const { data, error, loading } = useApi(loadComparison);
  const models = data?.comparison.models ?? [];
  const controlled = models.filter((m) => m.track.startsWith("Controlled"));
  const benchmark = models.filter((m) => !m.track.startsWith("Controlled"));

  return (
    <div>
      <PageHeader
        title="Model Comparison"
        description="Local, centralised and federated models are compared on the same test set with the same classifier (SGD logistic regression). Random Forest is shown separately as an additional benchmark."
      />
      <StateView loading={loading} error={error} empty={!data} emptyText="No comparison results yet.">
        {data && (
          <>
            <div className="panel">
              <h3>Controlled comparison (same classifier)</h3>
              <ModelComparisonTable models={controlled} />
            </div>
            <div className="panel">
              <h3>Additional benchmark (Random Forest)</h3>
              <ModelComparisonTable models={benchmark} />
            </div>
            <div className="panel">
              <h3>F1-score and false-positive rate</h3>
              <ComparisonChart models={models} />
            </div>
            <h3 className="section-title">Fairness and objective checks</h3>
            <ObjectiveChecks data={data.validation} />
          </>
        )}
      </StateView>
    </div>
  );
}
