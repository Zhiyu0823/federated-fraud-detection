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

function PooledSummary({ scenario, targets }) {
  const o = scenario.official;
  const m = scenario.matched;
  const rows = [
    ["Federated", o.federated, m.federated],
    ["Local (each bank on its own test set, counts summed)", o.local, m.local],
    ["Centralized (context only)", o.centralized, m.centralized],
  ];
  const fprCi = ciLabel(o.ci_fpr);
  const f1Ci = ciLabel(o.ci_f1);
  const matchedCi = ciLabel(m.ci_fpr);

  return (
    <>
      <div className="grid cols-3">
        <div className="panel headline-card">
          <div className="headline-top"><span className="label">FPR reduction vs Local</span><span className={`badge ${fprCi.tone}`}>ΔFPR CI: {fprCi.text}</span></div>
          <div className="headline-value">{msPct(o.fpr_reduction)}</div>
          <div className="hint">Official threshold · seeds {perSeed(o.fpr_reduction.per_seed)} · reference {targets.fpr_reduction_percent}%</div>
        </div>
        <div className="panel headline-card">
          <div className="headline-top"><span className="label">F1 difference (Fed − Local)</span><span className={`badge ${f1Ci.tone}`}>ΔF1 CI: {f1Ci.text}</span></div>
          <div className="headline-value">{signed(o.delta_f1.mean, 3)} <span className="muted">± {o.delta_f1.sd.toFixed(3)}</span></div>
          <div className="hint">Federated {ms(o.federated.f1)} · Local {ms(o.local.f1)}</div>
        </div>
        <div className="panel headline-card">
          <div className="headline-top"><span className="label">At matched recall {targets.matched_recall}</span><span className={`badge ${MATCHED_TONE[scenario.matched_badge]}`}>{scenario.matched_badge}</span></div>
          <div className="headline-value">{msPct(m.fpr_reduction)}</div>
          <div className="hint">Seeds {perSeed(m.fpr_reduction.per_seed)} · ΔFPR CI: {matchedCi.text}. {scenario.matched_badge_reason}</div>
        </div>
      </div>

      <div className="panel">
        <h3>Pooled results · {scenario.label}</h3>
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
          Mean ± SD over seeds. Every model is scored on the same three bank test populations; Local = each bank's own model on its
          own customers. Matched recall: each model at the threshold reaching recall {targets.matched_recall} on validation, so false
          positives are compared at about the same detection rate.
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
      <p className="muted scenario-description">
        {scenario.split} · {scenario.description} Mean across seeds {data.seeds.join(", ")} (run {data.run_id}).
      </p>

      <PooledSummary scenario={scenario} targets={data.targets} />

      <div className="panel">
        <h3>Bank A / B / C · Local vs Federated</h3>
        <BankComparisonTable rows={bankRows} showScenario={false} detailed caption={`Bank-level results for ${scenario.label}`} />
        <p className="muted table-note">
          Each bank's test set holds few frauds, so bank-level FPR percentages swing widely (a bank with 0 local false positives has no
          defined reduction); read the F1 and FP counts first. Thresholds for every model were chosen on the shared validation set.
        </p>
      </div>

      <div className="panel">
        <h3>Seed variance</h3>
        <p className="muted table-note">
          A seed changes the bank partition and the training order. Feature and Combined skew partitions are cut by Amount, so they are
          identical across seeds and only training order varies: their SD understates how much results would vary with a different
          partition.
        </p>
      </div>
    </>
  );
}

export default function ScenarioLocalFederated() {
  const { loading, sections } = useSections(LOADERS);
  return (
    <Section section={sections.noniid} loading={loading} title="Local vs Federated by scenario" className="plain">
      {(data) => <Content data={data} />}
    </Section>
  );
}
