import PageHeader from "../components/PageHeader";
import ModelVersionTable from "../components/ModelVersionTable";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

export default function ModelVersions() {
  const { data, error, loading } = useApi(api.modelVersions);

  return (
    <div>
      <PageHeader
        title="Model Versions"
        description="A version is created only when the training configuration changes. Re-running an identical configuration is recorded as a reproducibility check, not a new version."
      />
      <StateView loading={loading} error={error} empty={!data} emptyText="No model versions registered yet.">
        {data && (
          <>
            <div className="banner">
              Currently selected final model: <strong>{data.selected_version}</strong>
            </div>
            <div className="panel">
              <ModelVersionTable versions={data.versions} />
            </div>
          </>
        )}
      </StateView>
    </div>
  );
}
