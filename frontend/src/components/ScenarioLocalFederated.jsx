import { useState } from "react";
import BankComparisonTable from "./BankComparisonTable";
import Section from "./Section";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { MATCHED_TONE, ciLabel, ms, msPct, num, perSeed, signed } from "../evaluationFormat";

const LOADERS = { noniid: api.evaluationNonIid };

function fprPercent(summary) {
  return summary?.mean === null || summary?.mean === undefined
    ? "n/a"
    : `${(summary.mean * 100).toFixed(3)}% ± ${(summary.sd * 100).toFixed(3)}`;
}

function PooledSummary({ scenario, targets, runs }) {
  const o = scenario.official;
  const m = scenario.matched;
  const rows = [
    ["Federated", o.federated, m.federated],
    ["Local (each bank on its own test set, counts summed)", o.local, m.local],
    ["Centralized reference", o.centralized, m.centralized],
  ];
  const fprCi = ciLabel(o.ci_fpr);
  const f1Ci = ciLabel(o.ci_f1);
  const matchedCi = ciLabel(m.ci_fpr);

  return (
    <>
      <div className="grid cols-3">
        <div className="panel headline-card">
          <div className="headline-top"><span className="label">FPR change vs Local</span><span className={`badge ${fprCi.tone}`}>ΔFPR CI: {fprCi.text}</span></div>
          <div className="headline-value">{msPct(o.fpr_reduction)}</div>
          <div className="hint">At validation-selected threshold · Runs: {perSeed(o.fpr_reduction.per_seed)}</div>
        </div>
        <div className="panel headline-card">
          <div className="headline-top"><span className="label">F1 difference (Fed − Local)</span><span className={`badge ${f1Ci.tone}`}>ΔF1 CI: {f1Ci.text}</span></div>
          <div className="headline-value">{signed(o.delta_f1.mean, 3)} <span className="muted">± {o.delta_f1.sd.toFixed(3)}</span></div>
          <div className="hint">Federated {ms(o.federated.f1)} · Local {ms(o.local.f1)}</div>
        </div>
        <div className="panel headline-card">
          <div className="headline-top"><span className="label">FPR change at matched recall</span><span className={`badge ${matchedCi.tone}`}>ΔFPR CI: {matchedCi.text}</span></div>
          <div className="headline-value">{msPct(m.fpr_reduction)}</div>
          <div className="hint">Validation recall {targets.matched_recall} · Runs: {perSeed(m.fpr_reduction.per_seed)}</div>
          {scenario.matched_badge_reason && (
            <div className="hint matched-reading">
              <span className={`badge ${MATCHED_TONE[scenario.matched_badge]}`}>{scenario.matched_badge}</span> {scenario.matched_badge_reason}
            </div>
          )}
        </div>
      </div>

      <div className="panel">
        <h3>Pooled model comparison · {scenario.label}</h3>
        <div className="table-scroll" role="region" aria-label={`Pooled results for ${scenario.label}`} tabIndex={0}>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>F1</th>
                <th>Recall</th>
                <th>FP per test set</th>
                <th>FPR</th>
                <th>Matched recall: recall</th>
                <th>Matched recall: FP</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(([label, official, matched]) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  <td>{ms(official.f1)}</td>
                  <td>{ms(official.recall)}</td>
                  <td>{num(official.fp.mean, 1)}</td>
                  <td>{fprPercent(official.fpr)}</td>
                  <td>{ms(matched.recall)}</td>
                  <td>{num(matched.fp.mean, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted table-note">
          Mean ± SD across {runs} runs. Local results pool each bank model on its own institutional test population. Matched-recall
          results use thresholds targeting {targets.matched_recall} validation recall.
        </p>
      </div>
    </>
  );
}

function Content({ data }) {
  const [selected, setSelected] = useState(data.scenarios.find((s) => s.role === "primary")?.key ?? data.scenarios[0].key);
  const scenario = data.scenarios.find((s) => s.key === selected);
  const bankRows = scenario.banks.map((b) => ({ scenario, ...b }));

  return (
    <>
      <div className="scenario-pills" role="group" aria-label="Scenario">
        {data.scenarios.map((s) => (
          <button key={s.key} type="button" className={`scenario-pill${selected === s.key ? " active" : ""}`}
            aria-pressed={selected === s.key} onClick={() => setSelected(s.key)}>
            {s.role === "baseline" ? `${s.label} baseline` : s.label}
          </button>
        ))}
      </div>
      <p className="muted scenario-description">{scenario.split} · {scenario.description}</p>

      <PooledSummary scenario={scenario} targets={data.targets} runs={data.seeds.length} />

      <div className="panel">
        <h3>Institution-level comparison · Bank A / B / C</h3>
        <BankComparisonTable rows={bankRows} showScenario={false} detailed caption={`Bank-level results for ${scenario.label}`} />
        <p className="muted table-note">
          Each bank's test set holds few frauds, so bank-level FPR percentages swing widely (a bank with 0 local false positives has no
          defined reduction); read the F1 and FP counts first. Thresholds for every model were chosen on the shared validation set.
        </p>
      </div>

      <details className="panel metadata-section">
        <summary>Run variability</summary>
        <p className="muted table-note">
          Partitioning varies across runs for IID, Quantity and Label scenarios. Feature and Combined scenarios use fixed amount-based
          partitions, so their run-to-run variation mainly reflects training order.
        </p>
      </details>
    </>
  );
}

export default function ScenarioLocalFederated() {
  const { loading, sections } = useSections(LOADERS);
  return (
    <Section section={sections.noniid} loading={loading} title="Scenario performance" className="plain">
      {(data) => <Content data={data} />}
    </Section>
  );
}
