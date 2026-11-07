import { useState } from "react";
import StatusBadge from "../components/StatusBadge";
import F1DotPlot from "../components/F1DotPlot";
import FprReductionBars from "../components/FprReductionBars";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { ms, msPct, num, pct, perSeed, range } from "../evaluationFormat";
import { securityIndicators } from "../securityIndicators";

const LOADERS = {
  noniid: api.evaluationNonIid,
  active: api.activeModel,
  health: api.health,
  security: api.securityStatus,
  evidence: api.evaluationPrivacy,
};

// Rule constant (not a metric): mean PR-AUC within this of Centralized
// counts as comparable.
const COMPARABLE_PR_AUC = 0.02;

function Badge({ tone, children }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

function Kpi({ label, badge, value, children }) {
  return (
    <div className="panel headline-card">
      <div className="headline-top">
        <span className="label">{label}</span>
        {badge}
      </div>
      <div className="headline-value">{value}</div>
      <div className="hint">{children}</div>
    </div>
  );
}

function significantAll(ci) {
  return ci.seeds > 0 && ci.favours_federated === ci.seeds;
}

// Operational reading of the FPR result (no pass/fail wording).
function reductionBadge(scenarios, reference) {
  if (scenarios.every((s) => s.meets_fpr_target)) return <Badge tone="pass">At or above {reference}% reference</Badge>;
  if (scenarios.some((s) => (s.official.fpr_reduction.mean ?? -Infinity) >= reference)) return <Badge tone="warn">Mixed against {reference}% reference</Badge>;
  return <Badge tone="warn">Below {reference}% reference</Badge>;
}

function comparability(scenarios) {
  const gap = Math.max(...scenarios.map((s) => Math.abs(s.official.federated.pr_auc.mean - s.official.centralized.pr_auc.mean)));
  return gap < COMPARABLE_PR_AUC;
}

function KpiCards({ scenarios, targets, single }) {
  const comparable = comparability(scenarios);
  const f1Ok = scenarios.every((s) => s.f1_target_all_seeds);
  const fedF1 = scenarios.map((s) => s.official.federated.f1.mean);
  const localF1 = scenarios.map((s) => s.official.local.f1.mean);
  const prFed = scenarios.map((s) => s.official.federated.pr_auc.mean);
  const prCen = scenarios.map((s) => s.official.centralized.pr_auc.mean);
  const rocFed = scenarios.map((s) => s.official.federated.roc_auc.mean);
  const s = single ? scenarios[0] : null;
  const f3 = (v) => num(v, 3);

  return (
    <div className="grid cols-3">
      <Kpi label="Federated F1" value={s ? ms(s.official.federated.f1) : range(fedF1, f3)}
        badge={<Badge tone={f1Ok ? "pass" : "warn"}>{f1Ok ? "Above" : "Below"} {targets.f1.toFixed(2)} benchmark</Badge>}>
        Mean across 3 seeds · Local {s ? ms(s.official.local.f1) : range(localF1, f3)}
      </Kpi>
      <Kpi label="FPR reduction vs Local" value={s ? msPct(s.official.fpr_reduction) : range(scenarios.map((x) => x.official.fpr_reduction.mean), (v) => pct(v, 1))}
        badge={reductionBadge(scenarios, targets.fpr_reduction_percent)}>
        Positive values = fewer false positives than local models{s ? ` · seeds ${perSeed(s.official.fpr_reduction.per_seed)}` : ""}
      </Kpi>
      <Kpi label="Federated vs Centralized" value={comparable ? "Comparable" : "Gap"}
        badge={<Badge tone={comparable ? "pass" : "warn"}>{comparable ? "Comparable" : "Gap"}</Badge>}>
        PR-AUC fed {range(prFed, f3)} · centralized {range(prCen, f3)}
        <br />ROC-AUC fed {range(rocFed, f3)}
      </Kpi>
    </div>
  );
}

function Takeaway({ primary }) {
  const comparable = comparability(primary);
  const consistent = primary.every((s) => s.meets_fpr_target);
  const strongest = [...primary]
    .sort((a, b) => Math.abs(b.official.delta_f1.mean) - Math.abs(a.official.delta_f1.mean))
    .slice(0, 2)
    .map((s) => s.label.replace(" skew", "").toLowerCase());
  return (
    <div className="panel takeaway">
      <h3>Key takeaway</h3>
      <p>
        Federated learning {comparable ? "maintained comparable" : "did not maintain comparable"} fraud-detection performance
        across heterogeneous institutional settings, {consistent ? "and consistently reduced" : "but did not consistently reduce"} false
        positives relative to independently trained local models.
      </p>
      <p className="muted">The strongest performance differences appear under {strongest.join(" and ")} distribution shifts.</p>
    </div>
  );
}

export default function Overview() {
  const { loading, sections } = useSections(LOADERS);
  const [selected, setSelected] = useState("all");
  const noniid = sections.noniid?.data;
  const scenarios = noniid?.scenarios ?? [];
  const primary = scenarios.filter((s) => s.role === "primary");
  const current = scenarios.find((s) => s.key === selected);
  const health = sections.health?.data;
  const modelFiles = health ? (health.components.federated_model && health.components.shared_scaler ? "Present" : "Missing") : null;
  const seedText = noniid ? `seeds ${noniid.seeds.slice(0, -1).join(", ")} and ${noniid.seeds.at(-1)}` : "";
  const label = (s) => (s.role === "baseline" ? `${s.label} baseline` : s.label);

  const options = [{ key: "all", label: "All non-IID" }, ...scenarios.map((s) => ({ key: s.key, label: label(s) }))];
  const context = selected === "all"
    ? `All ${primary.length} non-IID scenarios · values shown as mean across ${seedText}.`
    : `${current ? label(current) : ""} · mean across ${seedText}.`;

  return (
    <div>
      <header className="overview-header">
        <div>
          <h2>Fraud Analytics Overview</h2>
          <p className="muted">Federated fraud detection across 3 simulated institutions</p>
          {noniid && <p className="run-meta">Evaluation run: {noniid.run_id}</p>}
        </div>
        <dl className="meta">
          <div><dt>Dataset</dt><dd>Credit card fraud</dd></div>
          <div>
            <dt>Active model</dt>
            <dd>
              {sections.active?.data?.version ?? (loading ? "…" : "—")}
              {sections.active?.data && !sections.active.data.deployed_model_matches_registry && (
                <span className="badge warn" title="The model file used for prediction differs from the registry's selected version">Not the deployed file</span>
              )}
            </dd>
          </div>
          <div><dt>Evaluation</dt><dd>{noniid ? `${noniid.seeds.length} seeds (${noniid.seeds.join(", ")})` : "—"}</dd></div>
          <div><dt>Model files</dt><dd><StatusBadge status={modelFiles} /></dd></div>
        </dl>
      </header>

      {!loading && (
        <div className="security-row" role="group" aria-label="Security status">
          <span className="security-row-label">Security</span>
          {securityIndicators(sections.security?.data, sections.evidence?.data).map((i) => (
            <span key={i.key} className={`badge ${i.tone}`} title={i.detail}>{i.label}</span>
          ))}
        </div>
      )}

      <div className="setting-banner">
        <strong>Primary evaluation: Non-IID · IID used as controlled baseline</strong>
        <span>Results are evaluated across quantity, label, feature and combined institutional heterogeneity.</span>
      </div>

      <div className="scenario-pills" role="group" aria-label="Evaluation scenario">
        {options.map((o) => (
          <button key={o.key} type="button" className={`scenario-pill${selected === o.key ? " active" : ""}`}
            aria-pressed={selected === o.key} onClick={() => setSelected(o.key)}>
            {o.label}
          </button>
        ))}
      </div>
      <p className="muted scenario-description">{noniid ? context : ""}</p>

      {loading ? (
        <div className="panel"><p className="muted">Loading…</p></div>
      ) : sections.noniid.error ? (
        <div className="panel state error card-error" role="alert">
          <strong>Could not load the evaluation results.</strong>
          <div>{sections.noniid.error.message}</div>
        </div>
      ) : (
        <>
          <KpiCards scenarios={selected === "all" ? primary : [current]} targets={noniid.targets} single={selected !== "all"} />

          <div className="grid cols-2">
            <div className="panel">
              <h3>F1 by scenario</h3>
              <p className="muted chart-caption">Mean over 3 seeds · <span className="legend-dot fed" /> Federated <span className="legend-dot local" /> Local</p>
              <F1DotPlot
                rows={scenarios.map((s) => ({ label: label(s), fed: s.official.federated.f1.mean, local: s.official.local.f1.mean, significant: significantAll(s.official.ci_f1) }))}
                ariaLabel={`F1 by scenario, federated vs local: ${scenarios.map((s) => `${label(s)} ${num(s.official.federated.f1.mean, 3)} vs ${num(s.official.local.f1.mean, 3)}`).join("; ")}`}
              />
              <p className="muted chart-caption">* statistically significant difference based on paired bootstrap 95% CI</p>
            </div>
            <div className="panel">
              <h3>FPR reduction vs Local</h3>
              <p className="muted chart-caption">Mean over 3 seeds · right = fewer false positives than local · left = more</p>
              <FprReductionBars
                rows={scenarios.map((s) => ({ label: label(s), value: s.official.fpr_reduction.mean }))}
                target={noniid.targets.fpr_reduction_percent}
                ariaLabel={`FPR reduction vs local by scenario: ${scenarios.map((s) => `${label(s)} ${pct(s.official.fpr_reduction.mean, 1)}`).join("; ")}`}
              />
              <p className="muted chart-caption">Bank-level and matched-recall analysis is available on the Scenarios page.</p>
            </div>
          </div>

          <Takeaway primary={primary} />
        </>
      )}
    </div>
  );
}
