import { useState } from "react";
import { Link } from "react-router-dom";
import ErrorBanner from "../components/ErrorBanner";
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

// "noniid_20261017T105048Z" -> "17 Oct 2026"; null if the ID has no timestamp.
function runDate(runId) {
  const m = /(\d{4})(\d{2})(\d{2})T\d{6}Z/.exec(runId ?? "");
  if (!m) return null;
  return new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]))
    .toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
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
      <Kpi label="FPR change vs Local"
        value={s ? msPct(s.official.fpr_reduction) : range(values((o) => o.fpr_reduction), (v) => pct(v, 1))}
        badge={<Badge tone={status.tone}>{status.label}</Badge>}>
        Positive values = fewer false positives than local models
      </Kpi>
      <Kpi label="Federated vs Centralized" value={comparable ? "Comparable" : "Gap"}>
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

// Scenario names for running text, e.g. "feature and combined skew".
function joinNames(scenarios) {
  const names = scenarios.map((s) => s.label.replace(" skew", "").toLowerCase());
  return `${names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]} skew`;
}

// All non-IID summary, generated from the scenario means: F1 vs local,
// false positives vs local, and PR-AUC vs centralized.
function overallSummary(scenarios) {
  const n = scenarios.length;
  const delta = (s) => s.official.delta_f1.mean;
  const lower = scenarios.filter((s) => delta(s) <= -SIMILAR_F1);
  const gains = scenarios.filter((s) => delta(s) >= SIMILAR_F1).sort((a, b) => delta(b) - delta(a)).slice(0, 2);
  const gainText = gains.length
    ? `, with the largest gains under ${joinNames(gains)} (${gains.map((s) => `+${num(delta(s), 3)}`).join(" and ")})`
    : "";
  const f1 = lower.length === 0
    ? `Federated F1 matched or exceeded independently trained local models in every non-IID scenario${gainText}.`
    : lower.length === n
      ? "Federated F1 was lower than local models in every non-IID scenario."
      : `Federated F1 was lower than local models under ${joinNames(lower)} and matched or exceeded them elsewhere${gainText}.`;

  const more = scenarios.filter((s) => s.official.fpr_reduction.mean < 0).length;
  const fpr = more === 0
    ? "It produced fewer false positives than local models in every scenario."
    : more === n
      ? "It produced more false positives than local models in every scenario."
      : `It produced more false positives than local models in ${more > n / 2 ? "most" : "some"} scenarios (${more} of ${n}).`;

  const central = comparability(scenarios)
    ? "Its ranking performance (PR-AUC) remained close to centralized training in every scenario."
    : "Its ranking performance (PR-AUC) fell noticeably below centralized training in at least one scenario.";
  return `${f1} ${fpr} ${central}`;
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
          (FPR change vs local {pct(o.fpr_reduction.mean, 1)}).
        </p>
        <p className="muted">
          Review bank-level behaviour on the {scenariosLink} to identify which institutions benefit from federation and
          where false positives change.
        </p>
      </div>
    );
  }
  return (
    <div className="panel takeaway">
      <h3>Performance Summary</h3>
      <p>{overallSummary(primary)}</p>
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
  const version = sections.active?.data?.version;
  const context = current
    ? `${label(current)} · mean ± SD across ${runs} seeds.`
    : `Range of scenario means across ${primary.length} non-IID conditions, each averaged over ${runs} seeds.`;

  return (
    <div>
      <header className="overview-header">
        <div>
          <h2>Fraud Analytics Overview</h2>
          <p className="muted">Federated fraud detection across 3 institutions</p>
        </div>
        <dl className="meta">
          <div><dt>Dataset</dt><dd>Credit card fraud</dd></div>
          <div>
            <dt>Deployed model</dt>
            <dd>
              {sections.active?.data?.version ? (
                <Link to="/versions" title="Official test results are on the Versions page">{sections.active.data.version}</Link>
              ) : (loading ? "…" : "—")}
              {sections.active?.data && !sections.active.data.deployed_model_matches_registry && (
                <span className="badge warn" title="The model file used for prediction differs from the registry's selected version">Not the deployed file</span>
              )}
            </dd>
          </div>
          <div>
            <dt>Scenario seeds</dt>
            <dd title={noniid ? `Seeds ${noniid.seeds.join(", ")}` : undefined}>{noniid ? runs : "—"}</dd>
          </div>
          <div>
            <dt>Scenario run</dt>
            <dd title={noniid?.run_id || undefined}>
              {noniid?.run_id ? runDate(noniid.run_id) ?? noniid.run_id : "—"}
            </dd>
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
      <p className="muted scenario-description">
        {noniid && (
          <>
            {context} Official {version ? `${version} ` : ""}test results are on the{" "}
            <Link to="/versions">Versions page</Link>.
          </>
        )}
      </p>

      {loading ? (
        <div className="panel"><p className="muted">Loading…</p></div>
      ) : sections.noniid.error ? (
        <ErrorBanner error={sections.noniid.error} title="Could not load the evaluation results." />
      ) : (
        <>
          <KpiCards scenarios={current ? [current] : primary} single={Boolean(current)} />

          <div className="grid cols-2">
            <div className="panel">
              <h3>F1 by scenario</h3>
              <p className="muted chart-caption">Mean over {runs} seeds · <span className="legend-dot fed" /> Federated <span className="legend-dot local" /> Local</p>
              <F1DotPlot
                rows={scenarios.map((s) => ({ label: label(s), fed: s.official.federated.f1.mean, local: s.official.local.f1.mean }))}
                highlight={highlight}
                ariaLabel={`F1 by scenario, federated vs local: ${scenarios.map((s) => `${label(s)} ${num(s.official.federated.f1.mean, 3)} vs ${num(s.official.local.f1.mean, 3)}`).join("; ")}`}
              />
            </div>
            <div className="panel">
              <h3>FPR change vs Local</h3>
              <p className="muted chart-caption">Mean over {runs} seeds · right = fewer false positives than local · left = more</p>
              <FprReductionBars
                rows={scenarios.map((s) => ({
                  label: label(s),
                  value: s.official.fpr_reduction.mean,
                  fed: s.official.federated.fpr.mean,
                  local: s.official.local.fpr.mean,
                }))}
                highlight={highlight}
                ariaLabel={`FPR change vs local by scenario: ${scenarios.map((s) => `${label(s)} ${pct(s.official.fpr_reduction.mean, 1)}`).join("; ")}`}
              />
            </div>
          </div>

          <PerformanceSummary primary={primary} current={current} />
        </>
      )}
    </div>
  );
}
