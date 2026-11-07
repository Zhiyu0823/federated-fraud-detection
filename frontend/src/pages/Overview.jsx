import { useState } from "react";
import { Link } from "react-router-dom";
import StatusBadge from "../components/StatusBadge";
import F1DotPlot from "../components/F1DotPlot";
import FprReductionBars from "../components/FprReductionBars";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { ms, msPct, num, pct, range } from "../evaluationFormat";
import { securityIndicators } from "../securityIndicators";

const LOADERS = {
  noniid: api.evaluationNonIid,
  active: api.activeModel,
  health: api.health,
  security: api.securityStatus,
  evidence: api.evaluationPrivacy,
};

// Display rules, not results: mean PR-AUC within this of Centralized
// counts as comparable; a mean F1 change below this counts as similar.
const COMPARABLE_PR_AUC = 0.02;
const SIMILAR_F1 = 0.005;

// Operational readings of the false-positive change (no thresholds).
const FEWER = { label: "Fewer false positives", tone: "pass", phrase: "fewer false positives", overall: "fewer false positives overall" };
const MORE = { label: "Higher FPR on average", tone: "warn", phrase: "more false positives", overall: "more false positives overall" };
const MIXED = { label: "Mixed effect", tone: "neutral", overall: "a mixed effect on false positives across runs" };
const NOT_CONSISTENT = { label: "No consistent reduction", tone: "warn" };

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

// One scenario: the direction every run agrees on, else mixed. Several
// scenarios: the direction every scenario mean agrees on, else not consistent.
function fprStatus(scenarios) {
  if (scenarios.length === 1) {
    const reduction = scenarios[0].official.fpr_reduction;
    const runs = reduction.per_seed.map((p) => p.value).filter((v) => v !== null && v !== undefined);
    if (reduction.mean > 0 && runs.every((v) => v >= 0)) return FEWER;
    if (reduction.mean < 0 && runs.every((v) => v <= 0)) return MORE;
    return MIXED;
  }
  const means = scenarios.map((s) => s.official.fpr_reduction.mean);
  if (means.every((m) => m > 0)) return FEWER;
  if (means.every((m) => m < 0)) return MORE;
  return NOT_CONSISTENT;
}

function comparability(scenarios) {
  const gap = Math.max(...scenarios.map((s) => Math.abs(s.official.federated.pr_auc.mean - s.official.centralized.pr_auc.mean)));
  return gap < COMPARABLE_PR_AUC;
}

function KpiCards({ scenarios, single }) {
  const comparable = comparability(scenarios);
  const status = fprStatus(scenarios);
  const f3 = (v) => num(v, 3);
  const values = (pick) => scenarios.map((x) => pick(x.official).mean);
  const s = single ? scenarios[0] : null;
  const centralizedRoc = scenarios.every((x) => x.official.centralized.roc_auc?.mean != null);

  return (
    <div className="grid cols-3">
      <Kpi label="Federated F1" value={s ? ms(s.official.federated.f1) : range(values((o) => o.federated.f1), f3)}>
        Local: {s ? ms(s.official.local.f1) : range(values((o) => o.local.f1), f3)}
      </Kpi>
      <Kpi label="FPR reduction vs Local"
        value={s ? msPct(s.official.fpr_reduction) : range(values((o) => o.fpr_reduction), (v) => pct(v, 1))}
        badge={<Badge tone={status.tone}>{status.label}</Badge>}>
        Positive values = fewer false positives than local models
      </Kpi>
      <Kpi label="Federated vs Centralized" value={comparable ? "Comparable" : "Gap"}
        badge={<Badge tone={comparable ? "pass" : "warn"}>{comparable ? "Comparable" : "Gap"}</Badge>}>
        PR-AUC fed {range(values((o) => o.federated.pr_auc), f3)} · centralized {range(values((o) => o.centralized.pr_auc), f3)}
        {centralizedRoc && (
          <>
            <br />ROC-AUC fed {range(values((o) => o.federated.roc_auc), f3)} · centralized {range(values((o) => o.centralized.roc_auc), f3)}
          </>
        )}
      </Kpi>
    </div>
  );
}

// The two scenarios with the largest false-positive change, in page order.
function largestFprChanges(scenarios) {
  const top = [...scenarios]
    .sort((a, b) => Math.abs(b.official.fpr_reduction.mean) - Math.abs(a.official.fpr_reduction.mean))
    .slice(0, 2);
  return scenarios.filter((s) => top.includes(s)).map((s) => s.label.replace(" skew", "").toLowerCase());
}

function PerformanceSummary({ primary, current }) {
  const scenariosLink = <Link to="/scenarios">Scenarios page</Link>;
  if (current) {
    const o = current.official;
    const delta = o.delta_f1.mean;
    const f1 = delta >= SIMILAR_F1 ? "higher F1 than" : delta <= -SIMILAR_F1 ? "lower F1 than" : "similar F1 to";
    const name = current.role === "baseline" ? "the IID baseline" : current.label.toLowerCase();
    return (
      <div className="panel takeaway">
        <h3>Performance Summary</h3>
        <p>
          Under {name}, federated learning achieves {f1} independently trained local models
          ({num(o.federated.f1.mean, 3)} vs {num(o.local.f1.mean, 3)}), with {fprStatus([current]).overall}{" "}
          (FPR reduction vs local {pct(o.fpr_reduction.mean, 1)}).
        </p>
        <p className="muted">
          Review bank-level behaviour on the {scenariosLink} to identify which institutions benefit from federation and
          where false positives change.
        </p>
      </div>
    );
  }
  const status = fprStatus(primary);
  const largest = largestFprChanges(primary).join(" and ");
  return (
    <div className="panel takeaway">
      <h3>Performance Summary</h3>
      <p>
        {comparability(primary)
          ? "Federated learning maintained similar overall fraud-detection performance across the evaluated institutional conditions."
          : "Federated fraud-detection performance varied across the evaluated institutional conditions."}{" "}
        {status === NOT_CONSISTENT
          ? `False-positive behaviour varies by data distribution, with the largest differences observed under ${largest} distribution shifts.`
          : `Federated models produced ${status.phrase} than local models in every scenario, most under ${largest} distribution shifts.`}
      </p>
      <p className="muted">Select a scenario above for its details, or review bank-level behaviour on the {scenariosLink}.</p>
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
  const artifacts = health ? (health.components.federated_model && health.components.shared_scaler ? "Available" : "Missing") : null;
  const label = (s) => (s.role === "baseline" ? `${s.label} baseline` : s.label);
  const runs = noniid?.seeds.length;
  const highlight = current ? label(current) : null;

  const options = [{ key: "all", label: "All non-IID" }, ...scenarios.map((s) => ({ key: s.key, label: label(s) }))];
  const context = current
    ? `${label(current)} · mean ± SD across ${runs} evaluation runs.`
    : `Range of scenario means across ${primary.length} non-IID conditions.`;

  return (
    <div>
      <header className="overview-header">
        <div>
          <h2>Fraud Analytics Overview</h2>
          <p className="muted">Federated fraud detection across 3 institutions</p>
          {noniid && <p className="run-meta">Run ID: {noniid.run_id}</p>}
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
          <div>
            <dt>Evaluation runs</dt>
            <dd title={noniid ? `Seeds ${noniid.seeds.join(", ")}` : undefined}>{noniid ? `${runs} runs` : "—"}</dd>
          </div>
          <div><dt>Model artifacts</dt><dd><StatusBadge status={artifacts} /></dd></div>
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
        <strong>Scenario Analysis: Non-IID Conditions</strong>
        <span>Compare federated performance across quantity, label, feature and combined distribution shifts. IID is available as a baseline for comparison.</span>
      </div>

      <div className="scenario-pills" role="group" aria-label="Scenario">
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
          <KpiCards scenarios={current ? [current] : primary} single={Boolean(current)} />

          <div className="grid cols-2">
            <div className="panel">
              <h3>F1 by scenario</h3>
              <p className="muted chart-caption">Mean over {runs} runs · <span className="legend-dot fed" /> Federated <span className="legend-dot local" /> Local</p>
              <F1DotPlot
                rows={scenarios.map((s) => ({ label: label(s), fed: s.official.federated.f1.mean, local: s.official.local.f1.mean }))}
                highlight={highlight}
                ariaLabel={`F1 by scenario, federated vs local: ${scenarios.map((s) => `${label(s)} ${num(s.official.federated.f1.mean, 3)} vs ${num(s.official.local.f1.mean, 3)}`).join("; ")}`}
              />
            </div>
            <div className="panel">
              <h3>FPR reduction vs Local</h3>
              <p className="muted chart-caption">Mean over {runs} runs · right = fewer false positives than local · left = more</p>
              <FprReductionBars
                rows={scenarios.map((s) => ({ label: label(s), value: s.official.fpr_reduction.mean }))}
                highlight={highlight}
                ariaLabel={`FPR reduction vs local by scenario: ${scenarios.map((s) => `${label(s)} ${pct(s.official.fpr_reduction.mean, 1)}`).join("; ")}`}
              />
            </div>
          </div>

          <PerformanceSummary primary={primary} current={current} />
        </>
      )}
    </div>
  );
}
