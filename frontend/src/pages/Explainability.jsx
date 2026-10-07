import PageHeader from "../components/PageHeader";
import CoefficientChart from "../components/CoefficientChart";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

export default function Explainability() {
  const { data, error, loading } = useApi(api.explainLinear);

  return (
    <div>
      <PageHeader
        title="Explainability"
        description="For the federated logistic regression model, each feature has a coefficient. A positive coefficient pushes the prediction towards fraud; a negative one pushes it towards legitimate."
      />
      <StateView loading={loading} error={error} empty={!data}>
        {data && (
          <>
            <div className="banner">{data.caveat}</div>
            <div className="two-col">
              <div className="panel">
                <h3>Largest coefficients</h3>
                <CoefficientChart features={data.features} />
              </div>
              <div className="panel">
                <h3>All features</h3>
                <div className="table-wrap" style={{ maxHeight: 400, overflowY: "auto" }}>
                  <table>
                    <thead>
                      <tr><th>Feature</th><th>Coefficient</th><th>Effect</th></tr>
                    </thead>
                    <tbody>
                      {data.features.map((row) => (
                        <tr key={row.feature}>
                          <td>{row.feature}</td>
                          <td>{row.coefficient}</td>
                          <td>{row.direction}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </>
        )}
      </StateView>
    </div>
  );
}
