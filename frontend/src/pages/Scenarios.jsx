import PageHeader from "../components/PageHeader";
import ScenarioLocalFederated from "../components/ScenarioLocalFederated";

export default function Scenarios() {
  return (
    <div>
      <PageHeader
        title="Scenario Performance"
        description="Compare federated and local model behaviour across institutional data distributions."
      />
      <ScenarioLocalFederated />
    </div>
  );
}
