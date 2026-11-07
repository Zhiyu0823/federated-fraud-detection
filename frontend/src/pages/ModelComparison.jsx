import Section from "../components/Section";
import EpsilonCurveChart from "../components/EpsilonCurveChart";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { ciLabel, ms, msPct, num } from "../evaluationFormat";

const LOADERS = {
  noniid: api.evaluationNonIid,
  iid: api.evaluationIid,
  mlp: api.evaluationMlp,
  dp: api.differentialPrivacy,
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
    </>
  );
}

function bootstrapLine(bootstrap, family) {
  const keys = Object.keys(bootstrap).filter((k) => k.startsWith(`Federated ${family} - Centralized`) || k.startsWith(`Federated ${family} - Local ${family} (pooled)`));
  const significant = keys.filter((k) => bootstrap[k].excludes_zero > 0);
  return { keys, significant };
}

function IidCard({ data }) {
  const r = data.results.official;
  const { keys, significant } = bootstrapLine(data.bootstrap, "SGD");
  return (
    <>
      <div className="panel-head"><h3>IID controlled benchmark · common-test evaluation</h3><Badge tone="neutral">Controlled baseline</Badge></div>
      <div className="bank-stat"><span>Federated</span><strong>F1 {ms(r.federated.f1)} · FP {num(r.federated.fp.mean, 1)}</strong></div>
      <div className="bank-stat"><span>Centralized</span><strong>F1 {ms(r.centralized.f1)} · FP {num(r.centralized.fp.mean, 1)}</strong></div>
      <div className="bank-stat"><span>Local models · common-test average</span><strong>F1 {ms(r.local_pooled.f1)} · FP {num(r.local_pooled.fp_per_test_set.mean, 1)}</strong></div>
      <p className="muted">
        Every model is scored on the full common test set ({data.seeds.length} seeds). Local: the three bank models each scored on
        the whole test set, F1 from their summed counts and FP averaged per model, so it is not the bank-specific pooled
        definition used in the table above. FP = false positives per test set.{" "}
        {significant.length === 0
          ? `Bootstrap: no significant difference in F1, FPR or PR-AUC (${keys.length} comparisons × ${data.seeds.length} seeds). Federated matches centralized without sharing raw data.`
          : `Bootstrap: no significant difference except ${significant
              .map((k) => `${k.split(" | ")[1]} vs ${k.split(" - ")[1].split(" | ")[0]} (${data.bootstrap[k].excludes_zero}/${data.bootstrap[k].seeds} seeds, mean difference ${data.bootstrap[k].observed.mean > 0 ? "+" : ""}${data.bootstrap[k].observed.mean.toFixed(6)})`)
              .join("; ")}.`}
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
      <div className="bank-stat"><span>F1 fed / central / local</span><strong>{num(r.federated.f1.mean, 3)} / {num(r.centralized.f1.mean, 3)} / {num(r.local_pooled.f1.mean, 3)}</strong></div>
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

function DpCard({ data }) {
  const reference = data.points.find((p) => p.epsilon === null);
  const dp = data.points.filter((p) => p.epsilon !== null).sort((a, b) => a.epsilon - b.epsilon);
  const rejected = dp.reduce((sum, p) => sum + (p.rejected_updates ?? 0), 0);
  return (
    <>
      <div className="panel-head"><h3>Extension · differential privacy ({data.scenario.toUpperCase()})</h3><Badge tone="warn">{data.status}</Badge></div>
      <p className="muted">
        Each bank clips its update to L2 norm {data.clip_norm} and adds Gaussian noise calibrated to (ε, δ = {data.delta}) over{" "}
        {data.rounds} rounds. Privacy unit: {data.privacy_unit}. Mean ± SD over seeds {data.seeds.join(", ")}.
      </p>
      <EpsilonCurveChart points={data.points} />
      <div className="table-scroll" role="region" aria-label="Differential privacy results" tabIndex={0}>
        <table>
          <thead>
            <tr><th>ε</th><th>Noise multiplier z</th><th>F1</th><th>Recall</th><th>FP per test set</th><th>PR-AUC</th></tr>
          </thead>
          <tbody>
            {dp.map((p) => (
              <tr key={p.epsilon}>
                <th scope="row">{p.epsilon}</th>
                <td>{num(p.noise_multiplier, 2)}</td>
                <td>{ms(p.f1)}</td>
                <td>{num(p.recall.mean, 3)}</td>
                <td>{num(p.fp.mean, 1)}</td>
                <td>{num(p.pr_auc.mean, 3)}</td>
              </tr>
            ))}
            {reference && (
              <tr className="baseline-row">
                <th scope="row">No DP</th><td>—</td><td>{ms(reference.f1)}</td><td>{num(reference.recall.mean, 3)}</td>
                <td>{num(reference.fp.mean, 1)}</td><td>{num(reference.pr_auc.mean, 3)}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="muted table-note">{data.note} Updates rejected by payload validation across all DP runs: {rejected}.</p>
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
        <Section section={sections.iid} loading={loading} title="IID baseline">{(data) => <IidCard data={data} />}</Section>
        <Section section={sections.mlp} loading={loading} title="MLP extension">{(data) => <MlpCard data={data} />}</Section>
      </div>

      <Section section={sections.dp} loading={loading} title="Differential privacy extension">{(data) => <DpCard data={data} />}</Section>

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
