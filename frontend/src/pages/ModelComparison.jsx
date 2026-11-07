import Section from "../components/Section";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { ms, msPct, num } from "../evaluationFormat";

const LOADERS = {
  noniid: api.evaluationNonIid,
  iid: api.evaluationIid,
  mlp: api.evaluationMlp,
};

function Badge({ tone, children }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

// ΔFPR (Federated − Local) bootstrap CI per run: which model has the
// significantly lower false-positive rate, if any.
function fprCiBadge(ci) {
  if (!ci || !ci.seeds) return { text: "n/a", tone: "neutral" };
  if (ci.favours_local > 0) {
    return { text: `Local FPR significantly lower · ${ci.favours_local}/${ci.seeds} runs`, tone: ci.favours_local >= 2 ? "fail" : "warn" };
  }
  if (ci.favours_federated > 0) return { text: `Federated FPR significantly lower · ${ci.favours_federated}/${ci.seeds} runs`, tone: "pass" };
  return { text: `Includes 0 (${ci.includes_zero}/${ci.seeds})`, tone: "neutral" };
}

const TABLE_METHOD = "FPR change = (FPR local − FPR federated) / FPR local × 100, from raw FP and TN counts per run, then mean ± SD over runs. "
  + "Matched recall: each model at the threshold that reaches the same validation recall. "
  + "95% CI: paired bootstrap per run (2,000 resamples); the badge counts runs whose CI excludes 0. "
  + "* Federated F1 significantly higher than local in every run.";

function ScenarioTable({ data }) {
  return (
    <>
      <h3>Scenario comparison</h3>
      <div className="table-scroll" role="region" aria-label="Scenario comparison" tabIndex={0}>
        <table className="comparison-table">
          <thead>
            <tr>
              <th>Scenario</th>
              <th>Federated F1</th>
              <th>Local F1</th>
              <th>Recall fed / local</th>
              <th>FPR change vs Local</th>
              <th>FPR change at matched recall</th>
              <th>FPR 95% CI</th>
            </tr>
          </thead>
          <tbody>
            {data.scenarios.map((s) => {
              const o = s.official;
              const star = o.ci_f1.seeds > 0 && o.ci_f1.favours_federated === o.ci_f1.seeds;
              const ci = fprCiBadge(o.ci_fpr);
              return (
                <tr key={s.key} className={s.role === "baseline" ? "baseline-row" : ""}>
                  <th scope="row">{s.label}{s.role === "baseline" && <span className="muted"> · baseline</span>}</th>
                  <td className={star ? "text-pass strong" : ""}>{ms(o.federated.f1)}{star ? " *" : ""}</td>
                  <td>{ms(o.local.f1)}</td>
                  <td>{num(o.federated.recall.mean, 3)} / {num(o.local.recall.mean, 3)}</td>
                  <td>{msPct(o.fpr_reduction)}</td>
                  <td>{msPct(s.matched.fpr_reduction)}</td>
                  <td><Badge tone={ci.tone}>{ci.text}</Badge></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted table-note">
        FPR change is calculated relative to independently trained local models. Values are reported as mean ± SD across{" "}
        {data.seeds.length} runs; positive values indicate lower federated FPR.{" "}
        <span className="info-hint" title={TABLE_METHOD} aria-label={TABLE_METHOD}>ⓘ</span>
      </p>
    </>
  );
}

const COMPARED_WITH = [["Centralized", "Federated SGD - Centralized SGD"], ["Local", "Federated SGD - Local SGD (pooled)"]];

function runCount(count, total) {
  return count === 1 ? "one run only" : `${count}/${total} runs`;
}

// One plain sentence for a metric across both comparisons, read from the
// per-run 95% CIs (direction of Federated − other model).
function metricSentence(bootstrap, metric, name) {
  const tested = COMPARED_WITH
    .map(([label, key]) => ({ label, e: bootstrap[`${key} | ${metric}`] }))
    .filter((c) => c.e);
  if (!tested.length) return "";
  const runs = tested[0].e.seeds;
  const who = (list) => (list.length === 2 ? "the comparison models" : list[0].label);
  const versus = tested.length === 2 ? "either Centralized or Local" : tested[0].label;
  const lower = tested.filter((c) => c.e.lower_seeds?.length > 0);
  const higher = tested.filter((c) => c.e.higher_seeds?.length > 0);
  const unknown = tested.some((c) => !c.e.lower_seeds && c.e.excludes_zero > 0);
  if (unknown) return `Federated ${name} differs significantly from ${versus} in at least one run.`;
  if (!lower.length && !higher.length) {
    return tested.length === 1
      ? `Federated and ${tested[0].label} ${name} do not differ significantly across the ${runs} runs.`
      : `Federated ${name} is not significantly different from ${versus} across the ${runs} runs.`;
  }
  const parts = [
    lower.length > 0 && `significantly lower than ${who(lower)} in ${runCount(Math.max(...lower.map((c) => c.e.lower_seeds.length)), runs)}`,
    higher.length > 0 && `significantly higher than ${who(higher)} in ${runCount(Math.max(...higher.map((c) => c.e.higher_seeds.length)), runs)}`,
  ].filter(Boolean);
  return `Federated ${name} is ${parts.join(" and ")}; otherwise, differences are not significant.`;
}

const PR_AUC_NOTE = "PR-AUC is compared with Centralized only: the three separate local models have no single score to rank.";

function IidCard({ data }) {
  const r = data.results.official;
  return (
    <>
      <div className="panel-head"><h3>IID Common-Test Comparison</h3><Badge tone="neutral">IID baseline</Badge></div>
      <div className="bank-stat"><span>Federated</span><strong>F1 {ms(r.federated.f1)} · FP {num(r.federated.fp.mean, 1)}</strong></div>
      <div className="bank-stat"><span>Centralized</span><strong>F1 {ms(r.centralized.f1)} · FP {num(r.centralized.fp.mean, 1)}</strong></div>
      <div className="bank-stat"><span>Local models</span><strong>F1 {ms(r.local_pooled.f1)} · FP {num(r.local_pooled.fp_per_test_set.mean, 1)}</strong></div>
      <details className="card-details">
        <summary>Evaluation details</summary>
        <h4>Evaluation setup</h4>
        <p className="muted">
          All models are evaluated on the same held-out common test set across {data.seeds.length} runs. Local results combine
          the three bank-specific models evaluated on this shared test set. This differs from the scenario table above, where
          each local model is evaluated on its own institutional test population.
        </p>
        <h4>Statistical comparison</h4>
        <p className="muted">
          {metricSentence(data.bootstrap, "F1-score", "F1")}{" "}
          {metricSentence(data.bootstrap, "False Positive Rate", "FPR")}{" "}
          {metricSentence(data.bootstrap, "PR-AUC", "PR-AUC")}{" "}
          <span className="info-hint" title={PR_AUC_NOTE} aria-label={PR_AUC_NOTE}>ⓘ</span>
        </p>
      </details>
    </>
  );
}

// Federated − Centralized PR-AUC CIs: which model is significantly higher, in how many runs.
function prDifference(pr) {
  const parts = [
    pr.lower_seeds?.length > 0 && `Centralized PR-AUC significantly higher in ${pr.lower_seeds.length}/${pr.seeds} runs`,
    pr.higher_seeds?.length > 0 && `Federated PR-AUC significantly higher in ${pr.higher_seeds.length}/${pr.seeds} runs`,
  ].filter(Boolean);
  return parts.length ? parts.join(" · ") : `No significant PR-AUC difference (${pr.seeds} runs)`;
}

function MlpCard({ data }) {
  const r = data.results.official;
  const pr = data.bootstrap["Federated MLP - Centralized MLP | PR-AUC"];
  const prSignificant = pr && pr.excludes_zero > 0;
  return (
    <>
      <div className="panel-head"><h3>MLP Comparison · IID</h3><Badge tone="neutral">Alternative model</Badge></div>
      <div className="bank-stat"><span>F1 fed / central / local</span><strong>{num(r.federated.f1.mean, 3)} / {num(r.centralized.f1.mean, 3)} / {num(r.local_pooled.f1.mean, 3)}</strong></div>
      <div className="bank-stat"><span>FPR change vs Local</span><strong>{msPct(r.fpr_reduction_vs_local)}</strong></div>
      <div className="bank-stat"><span>FPR change at matched recall</span><strong>{msPct(data.results.matched.fpr_reduction_vs_local)}</strong></div>
      <div className="bank-stat">
        <span>PR-AUC</span>
        <span className="test-result">
          <strong className={prSignificant ? "text-fail" : ""}>Fed {num(r.federated.pr_auc.mean, 3)} · Centralized {num(r.centralized.pr_auc.mean, 3)}</strong>
          {pr && <span className="field-hint">{prDifference(pr)}</span>}
        </span>
      </div>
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
        <span className="badge neutral">Non-IID scenarios</span>
        <span className="badge neutral">IID baseline</span>
        <span className="badge neutral">
          {sections.noniid?.data ? `${sections.noniid.data.seeds.length} runs` : "Runs"} · Bootstrap 95% CI
        </span>
      </div>

      <Section section={sections.noniid} loading={loading} title="Scenario comparison">{(data) => <ScenarioTable data={data} />}</Section>

      <div className="grid cols-2 align-start">
        <Section section={sections.iid} loading={loading} title="IID Common-Test Comparison">{(data) => <IidCard data={data} />}</Section>
        <Section section={sections.mlp} loading={loading} title="MLP Comparison">{(data) => <MlpCard data={data} />}</Section>
      </div>

      <details className="panel metadata-section">
        <summary>Evaluation notes</summary>
        <ul className="explanation-notes evaluation-notes">
          <li><strong>Local evaluation</strong> — Each bank model is evaluated on its assigned test population before counts are pooled. The IID common-test panel uses a shared test set.</li>
          <li><strong>Threshold selection</strong> — Thresholds are selected using validation data only.</li>
          <li><strong>Validation vs Test</strong> — Held-out test metrics provide the final generalisation estimate.</li>
        </ul>
      </details>
    </div>
  );
}
