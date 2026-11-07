import { Link } from "react-router-dom";
import Section from "../components/Section";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { ciLabel, ms, msPct, num } from "../evaluationFormat";

const LOADERS = {
  noniid: api.evaluationNonIid,
  iid: api.evaluationIid,
  mlp: api.evaluationMlp,
};

function Badge({ tone, children }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

// Scenario-level statement about the MEAN reduction (individual seeds can
// still exceed the reference, which the per-seed column shows).
function meanTargetSentence(scenarios, target) {
  const meeting = scenarios.filter((s) => (s.official.fpr_reduction.mean ?? -Infinity) >= target);
  if (meeting.length === 0) return `No scenario shows a mean FPR reduction of ≥${target}%.`;
  return `${meeting.map((s) => s.label).join(", ")} ${meeting.length === 1 ? "shows" : "show"} a mean FPR reduction of ≥${target}%.`;
}

function PooledTable({ data }) {
  const target = data.targets.fpr_reduction_percent;
  return (
    <>
      <h3>Pooled results by scenario</h3>
      <div className="table-scroll" role="region" aria-label="Pooled results by scenario" tabIndex={0}>
        <table>
          <thead>
            <tr>
              <th>Scenario</th>
              <th>Fed F1</th>
              <th>Local F1</th>
              <th>Recall fed / local</th>
              <th>FPR reduction (official threshold)</th>
              <th>At matched recall</th>
              <th>Seeds at or above {target}% reference</th>
              <th>ΔFPR 95% CI</th>
            </tr>
          </thead>
          <tbody>
            {data.scenarios.map((s) => {
              const o = s.official;
              const star = o.ci_f1.seeds > 0 && o.ci_f1.favours_federated === o.ci_f1.seeds;
              const ci = ciLabel(o.ci_fpr);
              return (
                <tr key={s.key} className={s.role === "baseline" ? "baseline-row" : ""}>
                  <th scope="row">{s.label}{s.role === "baseline" && <span className="muted"> · baseline</span>}</th>
                  <td className={star ? "text-pass strong" : ""}>{ms(o.federated.f1)}{star ? " *" : ""}</td>
                  <td>{ms(o.local.f1)}</td>
                  <td>{num(o.federated.recall.mean, 3)} / {num(o.local.recall.mean, 3)}</td>
                  <td>{msPct(o.fpr_reduction)}</td>
                  <td>{msPct(s.matched.fpr_reduction)}</td>
                  <td>{o.seeds_meeting_target}/{o.fpr_reduction.n}</td>
                  <td><Badge tone={ci.tone}>{ci.text}</Badge></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted table-note">
        FPR reduction = (FPR<sub>local</sub> − FPR<sub>fed</sub>) / FPR<sub>local</sub> × 100, from raw FP and TN counts per seed, then mean ± SD over
        seeds {data.seeds.join(", ")}. * Federated F1 significantly higher than local in every seed (paired bootstrap 95% CI excludes 0).{" "}
        <strong>{meanTargetSentence(data.scenarios, target)}</strong>
      </p>
      <p className="muted table-note">Bank-level results are on the <Link to="/scenarios">Scenarios page</Link>.</p>
    </>
  );
}

const BOOTSTRAP_METRICS = [["F1-score", "F1"], ["False Positive Rate", "FPR"], ["PR-AUC", "PR-AUC"]];

// One plain sentence per comparison, read from the per-seed 95% CIs.
function ciSentence(bootstrap, comparison) {
  const parts = BOOTSTRAP_METRICS.map(([metric, name]) => {
    const e = bootstrap[`${comparison} | ${metric}`];
    if (!e) return `${name} not tested`;
    if (!e.higher_seeds || !e.lower_seeds) {
      // Older API without the direction: report the count only, never "no difference".
      return e.excludes_zero
        ? `${name} 95% CI excludes 0 in ${e.excludes_zero}/${e.seeds} seeds`
        : `${name} no significant difference (95% CI includes 0 in all ${e.seeds} seeds)`;
    }
    const significant = [
      e.higher_seeds.length > 0 && `Federated higher in seed ${e.higher_seeds.join(", ")}`,
      e.lower_seeds.length > 0 && `Federated lower in seed ${e.lower_seeds.join(", ")}`,
    ].filter(Boolean);
    if (!significant.length) return `${name} no significant difference (95% CI includes 0 in all ${e.seeds} seeds)`;
    const rest = e.seeds - e.higher_seeds.length - e.lower_seeds.length;
    return `${name} ${significant.join(", ")} (95% CI excludes 0), no significant difference in the other ${rest}`;
  });
  return `${parts.join("; ")}.`;
}

function IidCard({ data, noniid }) {
  const r = data.results.official;
  const iidLocal = noniid?.scenarios.find((s) => s.key === "iid")?.official.local.f1;
  return (
    <>
      <div className="panel-head"><h3>IID controlled benchmark · common-test evaluation</h3><Badge tone="neutral">Controlled baseline</Badge></div>
      <div className="bank-stat"><span>Federated</span><strong>F1 {ms(r.federated.f1)} · FP {num(r.federated.fp.mean, 1)}</strong></div>
      <div className="bank-stat"><span>Centralized</span><strong>F1 {ms(r.centralized.f1)} · FP {num(r.centralized.fp.mean, 1)}</strong></div>
      <div className="bank-stat">
        <span>Local · each bank model scored on the whole common test set</span>
        <strong>F1 {ms(r.local_pooled.f1)} · FP {num(r.local_pooled.fp_per_test_set.mean, 1)}</strong>
      </div>
      <p className="muted">
        Every model is scored on the full common test set ({data.seeds.length} seeds); FP = false positives per test set.
        Local here uses the three bank models' summed counts on that set
        {iidLocal ? `, so its F1 differs from the table above (${ms(iidLocal)}), where each bank's model is scored on its own test slice` : ""};
        the bootstrap below uses this common-test definition.
      </p>
      <p className="muted">
        <strong>vs Centralized:</strong> {ciSentence(data.bootstrap, "Federated SGD - Centralized SGD")}{" "}
        <strong>vs Local:</strong> {ciSentence(data.bootstrap, "Federated SGD - Local SGD (pooled)")}{" "}
        PR-AUC is not compared with Local because three separate local models have no single score to rank.
      </p>
    </>
  );
}

function MlpCard({ data }) {
  const r = data.results.official;
  const prKey = "Federated MLP - Centralized MLP | PR-AUC";
  const pr = data.bootstrap[prKey];
  const prSignificant = pr && pr.excludes_zero > 0;
  return (
    <>
      <div className="panel-head"><h3>Extension · small MLP (IID)</h3><Badge tone="warn">{data.status}</Badge></div>
      <div className="bank-stat"><span>F1 fed / central / local (each bank model on the whole common test set)</span><strong>{num(r.federated.f1.mean, 3)} / {num(r.centralized.f1.mean, 3)} / {num(r.local_pooled.f1.mean, 3)}</strong></div>
      <div className="bank-stat"><span>FPR reduction vs local</span><strong>{msPct(r.fpr_reduction_vs_local)}</strong></div>
      <div className="bank-stat"><span>At matched recall</span><strong>{msPct(data.results.matched.fpr_reduction_vs_local)}</strong></div>
      <div className="bank-stat">
        <span>PR-AUC fed vs central</span>
        <strong className={prSignificant ? "text-fail" : ""}>
          {num(r.federated.pr_auc.mean, 3)} vs {num(r.centralized.pr_auc.mean, 3)}
          {pr ? ` (significant in ${pr.excludes_zero}/${pr.seeds} seeds)` : ""}
        </strong>
      </div>
      <p className="muted">{data.note}</p>
    </>
  );
}

export default function ModelComparison() {
  const { loading, sections } = useSections(LOADERS);

  return (
    <div>
      <div className="page-header">
        <h2>Model Comparison</h2>
        <p>Overall performance comparison of federated, local and centralized fraud-detection models across evaluation conditions.</p>
      </div>
      <div className="status-row">
        <span className="badge neutral">Primary: Non-IID</span>
        <span className="badge neutral">Baseline: IID</span>
        <span className="badge neutral">3 seeds · bootstrap 95% CI</span>
      </div>

      <Section section={sections.noniid} loading={loading} title="Pooled results">{(data) => <PooledTable data={data} />}</Section>

      <div className="grid cols-2 align-start">
        <Section section={sections.iid} loading={loading} title="IID baseline">{(data) => <IidCard data={data} noniid={sections.noniid?.data} />}</Section>
        <Section section={sections.mlp} loading={loading} title="MLP extension">{(data) => <MlpCard data={data} />}</Section>
      </div>

      <div className="panel">
        <h3>How to read these results</h3>
        <div className="grid cols-3 read-notes">
          <div><strong>Local pooled baseline</strong><p>Pooled table: each bank's model is scored on its own customers, then the confusion counts are summed. IID controlled benchmark card: a common-test evaluation, each local model on the full test set, false positives averaged per model.</p></div>
          <div><strong>Threshold selection</strong><p>Chosen on the shared validation set only; the test set is scored once per threshold.</p></div>
          <div><strong>Validation optimism</strong><p>Validation F1 is higher than test F1 because selection used the same validation set; the test numbers are the honest ones.</p></div>
        </div>
      </div>
    </div>
  );
}
