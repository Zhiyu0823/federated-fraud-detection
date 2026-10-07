import StatusBadge from "./StatusBadge";

export default function ObjectiveChecks({ data }) {
  const o = data.objectives;

  return (
    <>
      <div className="two-col">
        <div className="panel">
          <h3>Fairness checks (by design)</h3>
          {data.design_checks.map((check) => (
            <div className="bank-stat" key={check.check}>
              <span>
                {check.check} <span className="muted">— {check.source}</span>
              </span>
              <span className="badge neutral">By design</span>
            </div>
          ))}
        </div>

        <div className="panel">
          <h3>Objective validation</h3>
          <div className="bank-stat">
            <span>F1-score ≥ 0.60 (achieved {o["Federated F1"]})</span>
            <StatusBadge status={o["F1 Pass"]} />
          </div>
          <div className="bank-stat">
            <span>FPR reduction ≥ 15% (actual {o["FPR Reduction (%)"]}%)</span>
            <StatusBadge status={o["FPR Reduction Pass"]} />
          </div>
          <div className="bank-stat">
            <span>Raw transaction records transmitted = 0</span>
            <StatusBadge status={o["Objective 3 Data Locality Pass"]} />
          </div>
          <div className="bank-stat">
            <span>Overall performance objective</span>
            <StatusBadge status={o["Objective 2 Overall"]} />
          </div>
        </div>
      </div>
      <p className="muted">{data.note}</p>
    </>
  );
}
