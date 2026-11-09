import { useState } from "react";
import PageHeader from "../components/PageHeader";
import PrivacyStatusCard from "../components/PrivacyStatusCard";
import CommunicationLogTable from "../components/CommunicationLogTable";
import StatusBadge from "../components/StatusBadge";
import InfoHint from "../components/InfoHint";
import Section from "../components/Section";
import { api } from "../services/api";
import { useSections } from "../services/useSections";
import { BANKS, num } from "../evaluationFormat";

const LOADERS = {
  privacy: api.privacySummary,
  log: () => api.communicationLog(200),
  security: api.securityStatus,
  evidence: api.evaluationPrivacy,
  dp: api.differentialPrivacy,
  model: api.activeModel,
};

// F1 the dashboard treats as usable (its F1 benchmark), and the largest
// budget counted as meaningful privacy.
const USABLE_F1 = 0.6;
const MEANINGFUL_EPSILON = 10;

// Every value read from the DP evaluation run (/evaluation/dp).
function DifferentialPrivacy({ data }) {
  const points = data.points.filter((p) => p.epsilon !== null).sort((a, b) => a.epsilon - b.epsilon);
  const reference = data.points.find((p) => p.epsilon === null);
  const usable = points.find((p) => p.f1.mean >= USABLE_F1);
  const strict = points.filter((p) => p.epsilon <= MEANINGFUL_EPSILON).map((p) => p.f1.mean);
  // An evaluated alternative, not current system state: details collapsed.
  return (
    <details className="card-details collapsible-panel dp-details">
      <summary>
        <h3>Differential privacy</h3>
        <StatusBadge status="Evaluated, not enabled" />
      </summary>
      <p className="muted">
        Bank-level DP with {BANKS.length} institutions needs ε ≈ {usable ? usable.epsilon : "more than " + points.at(-1).epsilon} for
        usable F1 (≥ {USABLE_F1.toFixed(2)}{usable ? `; ${num(usable.f1.mean)} at ε = ${usable.epsilon}` : ""}, against{" "}
        {num(reference?.f1.mean)} without DP); meaningful privacy (ε ≤ {MEANINGFUL_EPSILON}) reduces F1 to{" "}
        {num(Math.min(...strict))}–{num(Math.max(...strict))}. Record-level DP (DP-SGD) is future work.
      </p>
      <p className="muted chart-caption">
        Run {data.run_id} · {data.scenario.toUpperCase()} partition · seeds {data.seeds.join(", ")} · δ = {data.delta} · clip
        norm {data.clip_norm} · {data.rounds} rounds · privacy unit: {data.privacy_unit}.
      </p>
    </details>
  );
}

// Compact result badge, with the evidence file in smaller text below.
function TestResultRow({ label, test }) {
  return (
    <div className="bank-stat">
      <span>{label}</span>
      <span className="test-result">
        <StatusBadge status={test.result} />
        {test.evidence && <span className="field-hint">{test.evidence}</span>}
      </span>
    </div>
  );
}

function PayloadValidation({ data }) {
  const verified = data.raw_records_basis.startsWith("verified");
  return (
    <>
      <h3>Payload validation</h3>
      <div className="bank-stat">
        <span>Raw transaction records transmitted</span>
        <strong>{data.raw_records_sent} <span className="muted">({verified ? "verified by payload validation" : "by design"})</span></strong>
      </div>
      <div className="bank-stat"><span>Parameters per model update</span><strong>{data.parameters_per_update} <span className="muted">(measured)</span></strong></div>
      <div className="bank-stat"><span>Rejected payloads in official training run</span><strong>{data.rejected_payloads}</strong></div>
      <div className="bank-stat">
        <span>Server-side checks logged</span>
        <StatusBadge status={data.payload_validation_logged ? "Recorded" : "Not recorded"} />
      </div>
      <div className="bank-stat">
        <span>Shared feature scaler</span>
        <span className="test-result">
          <strong>Computed from per-bank summary statistics (count, mean, M2); no raw data is pooled</strong>
          <span className="field-hint">
            {data.scaler_statistics_messages > 0
              ? `${data.scaler_statistics_passed}/${data.scaler_statistics_messages} scaler statistics messages in this log passed validation. `
              : "Logged as payload type scaler_statistics from the next pipeline run (the current log predates this). "}
            In this prototype the statistics are exchanged in-process, not sent over the Flower/TLS channel.
          </span>
        </span>
      </div>
      <p className="muted">
        Every update must contain exactly the expected parameter arrays (finite values, bounded change from the global model)
        and only aggregate metrics; anything else is rejected before aggregation and logged.
      </p>
    </>
  );
}

// The three layers, each read from evidence: what the official model relies
// on, which controls protected its training, and which extra mechanisms exist.
function PrivacyPosture({ evidence, security, model }) {
  const sa = security.future_privacy_enhancements;
  const enabled = evidence.secure_aggregation_enabled_official_run;
  const results = `The ${officialModel(model)} results shown on this dashboard were produced`;
  return (
    <div className="panel">
      <h3>Privacy and security posture</h3>
      <div className="official-run-note" role="note">
        <strong>Official training: {enabled ? "FedAvg with Secure Aggregation" : "plain FedAvg"}.</strong>{" "}
        {enabled ? `${results} with Secure Aggregation enabled.` : `${results} without Secure Aggregation enabled.`}
      </div>
      <div className="posture-grid">
        <section>
          <h4>Core federated-learning privacy</h4>
          <p className="muted posture-scope">Official model</p>
          <ul>
            <li>Raw transaction records remain local · <strong>{evidence.raw_records_sent}</strong> transmitted</li>
            <li>Clients send only model parameters and aggregate metrics</li>
            <li>No transaction rows are transmitted</li>
          </ul>
        </section>
        <section>
          <h4>Communication and security controls</h4>
          <p className="muted posture-scope">Official training infrastructure</p>
          <ul>
            <li>Server-authenticated TLS (one-way) · <StatusBadge status={security.tls_enabled ? "Enabled" : "Disabled"} /></li>
            <li>Per-client HMAC-SHA256 message authentication · <StatusBadge status={security.client_authentication} /></li>
            <li>Payload validation · <StatusBadge status={evidence.payload_validation_logged ? "Recorded" : "Not recorded"} /></li>
            <li>Server-side logging of every accepted or rejected payload</li>
          </ul>
        </section>
        <section>
          <h4>Additional privacy mechanisms</h4>
          <p className="muted posture-scope">Optional / evaluated</p>
          <ul>
            <li>
              Secure aggregation · <StatusBadge status={sa.secure_aggregation} />
              {sa.secure_aggregation_detail && <span className="field-hint">{sa.secure_aggregation_detail}</span>}
            </li>
            <li>Differential privacy · <StatusBadge status={sa.differential_privacy} /></li>
          </ul>
        </section>
      </div>
      <div className="callout-text residual-risk">
        <strong>Residual privacy risk:</strong> Raw records remain local, but model updates may still reveal information.{" "}
        {enabled
          ? "Secure Aggregation is enabled for the official model."
          : "Secure Aggregation is available as an optional safeguard."}
      </div>
    </div>
  );
}

// "the official Federated SGD v1 model", or "the official model" before the active model has loaded.
function officialModel(model) {
  return model?.version ? `official ${model.version}` : "official";
}

function SecureAggregation({ data, model }) {
  const e = data.secure_aggregation_evidence;
  const enabled = data.secure_aggregation_enabled_official_run;
  return (
    <details className="card-details collapsible-panel">
      <summary>
        <h3>Secure aggregation</h3>
        <StatusBadge status={data.secure_aggregation} />
      </summary>
      <p className="muted">
        {enabled
          ? `Secure Aggregation was enabled when the ${officialModel(model)} results were produced.`
          : <>Secure Aggregation is an optional privacy enhancement {data.secure_aggregation_tested ? "implemented and tested" : "implemented"} in this
            prototype. The {officialModel(model)} model was trained using standard FedAvg without Secure Aggregation enabled.</>}
      </p>
      <p className="muted">
        Each bank&apos;s sample-weighted model update is converted to fixed-point integers and protected using pairwise masks
        (modulo 2<sup>64</sup>). The masks cancel during aggregation, allowing the server to recover the aggregate FedAvg update
        without observing an individual bank&apos;s unmasked update. Switched on with <code>SECURE_AGGREGATION=1</code>.
      </p>
      <div className="bank-stat">
        <span>Official training run</span>
        <strong>
          {enabled ? "Enabled" : "Not enabled"}{" "}
          {data.secure_aggregation_official_run_basis && <InfoHint text={data.secure_aggregation_official_run_basis} />}
        </strong>
      </div>
      {e ? (
        <>
          <div className="bank-stat"><span>Aggregate vs plain FedAvg (unit test)</span><strong>max error {e.unit_max_error_vs_fedavg?.toExponential(1)}</strong></div>
          <div className="bank-stat"><span>Live run, {e.live_rounds} rounds: global model difference</span><strong>{e.live_max_parameter_difference?.toExponential(1)}</strong></div>
          <div className="bank-stat"><span>Masked updates accepted in the live run</span><strong>{e.live_masked_updates_accepted}</strong></div>
          {e.key_agreement && <div className="bank-stat"><span>Pair keys</span><strong>{e.key_agreement}</strong></div>}
          <div className="bank-stat"><span>Evidence</span><span className="field-hint">{e.run} · {e.evidence_dir}</span></div>
          <p className="muted table-note">
            Secure Aggregation testing verifies the optional implementation; it does not alter or replace the official model
            results.
          </p>
        </>
      ) : (
        <p className="muted">No test evidence yet (python -m unittest tests.test_secure_aggregation).</p>
      )}
      <ul className="explanation-notes muted">
        <li>Every bank must take part in every round; if one is missing the masks do not cancel and that round is skipped.</li>
        <li>
          The server can no longer check each bank's update size, so each bank clips its own update to the same bound before
          masking and the server checks the aggregate. This contains faulty banks; a malicious bank could skip the clipping, and
          proving it was applied would need zero-knowledge range proofs (future work).
        </li>
        <li>Sample counts are still sent in clear, as in plain FedAvg.</li>
        <li>
          Each pair of banks derives a shared mask secret using Diffie–Hellman; the server and other banks do not know that
          pair&apos;s secret. The public keys
          are assumed to reach the banks over an authenticated channel; a relay that could swap them could sit in the middle.
        </li>
      </ul>
    </details>
  );
}

function AnomalyDetectorPrivacy({ data }) {
  const d = data.anomaly_detector;
  if (!d) return <p className="muted">No anomaly detector information.</p>;
  const badge = {
    local_if: ["pass", "Trained locally"],
    federated_ae: ["warn", "Post-hoc design change"],
  }[d.kind] ?? ["neutral", "Central baseline"];
  const note = {
    local_if: "Each bank trains and runs its own Isolation Forest locally, so it needs no network channel. The central Isolation Forest, trained on pooled data, is kept only as the comparison baseline.",
    federated_ae: "The autoencoder runs over the same TLS channel, HMAC message authentication and payload validation as the classifier (opt-in secure aggregation works the same way). The central Isolation Forest, trained on pooled data, is kept only as the comparison baseline.",
  }[d.kind] ?? "The central baseline Isolation Forest is trained on the pooled training data of all banks.";
  return (
    <>
      <div className="panel-head">
        <h3>Anomaly detector</h3>
        <div className="chip-row inline panel-head-actions">
          <span className={`badge ${badge[0]}`}>{badge[1]}</span>
        </div>
      </div>
      <div className="bank-stat"><span>{d.name}</span><strong>{d.training}</strong></div>
      {d.kind === "local_if" ? (
        <>
          {/* "None" is scoped to anomaly-specific data: the detector reuses the federated scaler statistics. */}
          <div className="bank-stat">
            <span>Anomaly-specific data shared</span>
            <span className="test-result">
              <strong>None</strong>
              <span className="field-hint">
                No transaction rows, anomaly scores or trained Isolation Forest models are shared. The detector reuses the
                existing federated scaler statistics.
              </span>
            </span>
          </div>
          {/* Labels are used later, only to evaluate the detector; the detector itself never reads them. */}
          <div className="bank-stat"><span>Fraud labels used by detector</span><strong>No</strong></div>
        </>
      ) : (
        <>
          {d.shared.map((item) => <div className="bank-stat" key={item}><span>Shared</span><strong>{item}</strong></div>)}
          {d.not_shared.map((item) => <div className="bank-stat" key={item}><span>Not shared</span><strong>{item}</strong></div>)}
        </>
      )}
      <p className="muted">{note}</p>
    </>
  );
}

// HMAC is message authentication, not a digital signature. The server log
// and the stored test evidence keep their recorded wording ("signature
// verification failed"); only the display is reworded.
function macWording(text) {
  return String(text ?? "")
    .replace(/signature verification failed/gi, "HMAC verification failed")
    .replace(/\bsigned with another key\b/gi, "authenticated with another bank's key")
    .replace(/\bsignature\b/gi, "HMAC tag");
}

// Attack | Result | Details: the expected and observed evidence opens per row.
function AttackRow({ test }) {
  const [open, setOpen] = useState(false);
  const detailsId = `attack-${test.test}`;
  return (
    <>
      <tr>
        <th scope="row">{macWording(test.attack)}</th>
        <td className="attack-col">
          {test.passed ? <span className="badge pass">Rejected</span> : <StatusBadge status="FAIL" />}
        </td>
        <td className="attack-col">
          <button type="button" className="chip" aria-expanded={open} aria-controls={detailsId} onClick={() => setOpen((v) => !v)}>
            Details {open ? "▾" : "▸"}
          </button>
        </td>
      </tr>
      {open && (
        <tr id={detailsId} className="attack-details">
          <td colSpan={3}>
            <div><span className="muted">Expected</span> {macWording(test.expected)}</div>
            <div><span className="muted">Observed</span> {macWording(test.observed)}</div>
          </td>
        </tr>
      )}
    </>
  );
}

function AttackTests({ data }) {
  const tests = data.security_tests;
  if (!tests) return <p className="muted">Automated security tests have not been run yet (python -m unittest tests.test_security_integration).</p>;
  return (
    <>
      <div className="panel-head">
        <h3>Automated attack tests</h3>
        <StatusBadge status={tests.passed === tests.total ? "Verified" : "FAIL"} />
        <span className="muted">{tests.passed}/{tests.total} rejected as expected · {tests.run}</span>
      </div>
      <div className="table-wrap">
        <table className="attack-table">
          <thead>
            <tr><th>Attack</th><th className="attack-col">Result</th><th className="attack-col">Details</th></tr>
          </thead>
          <tbody>
            {tests.tests.map((t) => <AttackRow key={t.test} test={t} />)}
          </tbody>
        </table>
      </div>
      <p className="muted table-note">Live TLS server, two honest banks and one misbehaving bank per test; evidence logs under logs/security_tests/.</p>
    </>
  );
}

function SecureCommunication({ security }) {
  return (
    <>
      <h3>Secure communication</h3>
      <div className="bank-stat"><span>Server-authenticated TLS (one-way)</span><StatusBadge status={security.tls_enabled ? "Enabled" : "Disabled"} /></div>
      <div className="bank-stat">
        <span>TLS certificates</span>
        <StatusBadge status={Object.values(security.certificates).every(Boolean) ? "Present" : "Missing"} />
      </div>
      <TestResultRow label="Insecure connection test" test={security.unauthorised_connection_test} />
      <div className="bank-stat"><span>Client-update authentication</span><StatusBadge status={security.client_authentication} /></div>
      <div className="bank-stat">
        <span>Authentication method</span>
        <span className="test-result">
          <strong>{security.client_authentication_method}</strong>
          <span className="field-hint">{security.client_authentication_method_detail}</span>
        </span>
      </div>
      <TestResultRow label="Wrong-key client test" test={security.client_authentication_test} />
      <h3 style={{ marginTop: 18 }}>Additional privacy measures</h3>
      <div className="bank-stat">
        <span>Secure aggregation</span>
        <span className="test-result">
          <StatusBadge status={security.future_privacy_enhancements.secure_aggregation} />
          {security.future_privacy_enhancements.secure_aggregation_detail && (
            <span className="field-hint">{security.future_privacy_enhancements.secure_aggregation_detail}</span>
          )}
        </span>
      </div>
      <div className="bank-stat"><span>Differential privacy</span><StatusBadge status={security.future_privacy_enhancements.differential_privacy} /></div>
    </>
  );
}

export default function PrivacySecurity() {
  const { loading, sections } = useSections(LOADERS);
  return (
    <div>
      <PageHeader
        title="Privacy & Security"
        description="Evidence that raw transaction records stay local, how every incoming payload is checked, and the current state of communication security."
      />
      {sections.evidence?.data && sections.security?.data && !loading && (
        <PrivacyPosture evidence={sections.evidence.data} security={sections.security.data} model={sections.model?.data} />
      )}
      <div className="two-col">
        <Section section={sections.evidence} loading={loading} title="Payload validation">{(data) => <PayloadValidation data={data} />}</Section>
        <Section section={sections.security} loading={loading} title="Secure communication">{(data) => <SecureCommunication security={data} />}</Section>
      </div>
      <Section section={sections.evidence} loading={loading} title="Secure aggregation">
        {(data) => <SecureAggregation data={data} model={sections.model?.data} />}
      </Section>
      <Section section={sections.dp} loading={loading} title="Differential privacy">{(data) => <DifferentialPrivacy data={data} />}</Section>
      <Section section={sections.evidence} loading={loading} title="Anomaly detector">{(data) => <AnomalyDetectorPrivacy data={data} />}</Section>
      <Section section={sections.evidence} loading={loading} title="Automated attack tests">{(data) => <AttackTests data={data} />}</Section>
      {sections.privacy?.data && !loading ? <PrivacyStatusCard privacy={sections.privacy.data} /> : (
        <Section section={sections.privacy} loading={loading} title="Communication summary">{() => null}</Section>
      )}
      <Section section={sections.log} loading={loading} title="Communication log">
        {(data) => (<><h3>Communication log</h3><CommunicationLogTable events={data.events} /></>)}
      </Section>
    </div>
  );
}
