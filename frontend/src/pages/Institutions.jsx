import PageHeader from "../components/PageHeader";
import InstitutionCard from "../components/InstitutionCard";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

export default function Institutions() {
  const { data, error, loading } = useApi(api.institutions);

  return (
    <div>
      <PageHeader
        title="Institutions"
        description="Three simulated banks, each holding its own training partition. Records never leave their institution during federated training."
      />
      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <>
            <p className="muted">Partition mode: <strong>{data.partition_mode.toUpperCase()}</strong></p>
            <div className="grid cols-4">
              {Object.entries(data.institutions).map(([name, stats]) => (
                <InstitutionCard key={name} name={name} stats={stats} />
              ))}
            </div>
            <p className="muted">{data.raw_data_location}</p>
          </>
        )}
      </StateView>
    </div>
  );
}
