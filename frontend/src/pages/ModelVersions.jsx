import PageHeader from "../components/PageHeader";
import ModelVersionCard from "../components/ModelVersionCard";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

export default function ModelVersions() {
  const { data, error, loading } = useApi(api.modelVersions);

  return (
    <div>
      <PageHeader
        title="Model Versions"
        description="Track registered model versions and their training configuration. Repeated runs of the same configuration remain associated with the same model version."
      />
      <StateView loading={loading} error={error} empty={!data} emptyText="No model versions registered yet.">
        {data && (
          <div className="version-list">
            {data.versions.map((v) => <ModelVersionCard key={v.version} version={v} />)}
          </div>
        )}
      </StateView>
    </div>
  );
}
