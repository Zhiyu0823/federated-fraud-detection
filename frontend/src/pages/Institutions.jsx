import { useState } from "react";
import PageHeader from "../components/PageHeader";
import InstitutionCard from "../components/InstitutionCard";
import StateView from "../components/StateView";
import { api } from "../services/api";
import { useApi } from "../services/useApi";

function scenarioLabel(s) {
  return s.role === "baseline" ? `${s.label} baseline` : s.label;
}

export default function Institutions() {
  const { data, error, loading } = useApi(api.partitions);
  const [selected, setSelected] = useState("iid");
  const [seed, setSeed] = useState(null);

  const scenario = data?.scenarios.find((s) => s.key === selected) ?? data?.scenarios[0];
  const seeds = scenario ? Object.keys(scenario.seeds) : [];
  const activeSeed = seed && seeds.includes(seed) ? seed : seeds[0];
  const partition = scenario?.seeds[activeSeed];
  const checks = partition?.verification ?? [];

  return (
    <div>
      <PageHeader
        title="Institutions"
        description="Three simulated banks, each holding its own training partition. Raw transaction records remain within their institution during federated training."
      />
      <StateView loading={loading} error={error} empty={!data}>
        {scenario && partition && (
          <>
            <h3 className="section-title selector-title">Institution partition</h3>
            <div className="scenario-pills" role="group" aria-label="Partition scenario">
              {data.scenarios.map((s) => (
                <button key={s.key} type="button" className={`scenario-pill${scenario.key === s.key ? " active" : ""}`}
                  aria-pressed={scenario.key === s.key} onClick={() => setSelected(s.key)}>
                  {scenarioLabel(s)}
                </button>
              ))}
            </div>
            <p className="muted scenario-description">
              Each institution retains its assigned training partition locally. Values reflect the selected partition scenario.
            </p>

            <div className="panel partition-summary">
              <div>
                <strong>{scenarioLabel(scenario)}</strong> · {scenario.split}
                <div className="muted">{scenario.description}</div>
              </div>
              {scenario.identical_across_seeds ? (
                <span className="muted">Identical partition for seeds {seeds.join(", ")}</span>
              ) : (
                <div className="seed-selector">
                  <span className="muted">Partition seed:</span>
                  <div className="segmented" role="group" aria-label="Partition seed">
                    {seeds.map((s) => (
                      <button key={s} type="button" className={`segment${s === activeSeed ? " active" : ""}`}
                        aria-pressed={s === activeSeed} onClick={() => setSeed(s)}>
                        {s}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className="grid cols-3">
              {Object.entries(partition.banks).map(([name, stats]) => (
                <InstitutionCard key={name} name={name} stats={stats} />
              ))}
            </div>

            <p className="muted partition-footer">
              {partition.total_records.toLocaleString()} training records ·{" "}
              {scenario.identical_across_seeds ? "Same partition for every seed" : `Partition seed ${activeSeed}`}
              {checks.length > 0 && (
                <>
                  <br />
                  Partition checks: {checks.map((c) => (c.pass ? c.label : `${c.label} — check failed`)).join(" · ")}
                </>
              )}
            </p>
          </>
        )}
      </StateView>
    </div>
  );
}
