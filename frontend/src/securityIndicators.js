// Overview header badges, derived from /security/status and /evaluation/privacy.
// A missing source or evidence file never shows as healthy.
const REJECTED = "Rejected as expected";

function unavailable(key, name) {
  return { key, label: `${name} unavailable`, tone: "warn", detail: "Status could not be loaded." };
}

function tls(security) {
  if (!security) return unavailable("tls", "TLS");
  const key = "tls";
  if (!security.tls_enabled) return { key, label: "TLS disabled", tone: "fail", detail: "Federated traffic is not using TLS." };
  if (!Object.values(security.certificates).every(Boolean)) {
    return { key, label: "TLS certificates missing", tone: "fail", detail: "One or more TLS files are missing." };
  }
  const test = security.unauthorised_connection_test;
  if (test.result !== REJECTED) return { key, label: "TLS untested", tone: "warn", detail: "TLS is enabled; no insecure-connection test is recorded." };
  return { key, label: "TLS enabled", tone: "pass", detail: `Server authentication (one-way). ${test.evidence}` };
}

function hmac(security) {
  if (!security) return unavailable("hmac", "HMAC");
  const key = "hmac";
  if (security.client_authentication !== "Implemented") return { key, label: "HMAC keys missing", tone: "fail", detail: "The client key file was not found." };
  const test = security.client_authentication_test;
  if (test.result !== REJECTED) return { key, label: "HMAC untested", tone: "warn", detail: "HMAC is configured; no wrong-key test is recorded." };
  return { key, label: "HMAC auth enabled", tone: "pass", detail: `${security.client_authentication_method}. ${test.evidence}` };
}

function payload(evidence) {
  if (!evidence) return unavailable("payload", "Payload checks");
  const key = "payload";
  const tests = evidence.security_tests;
  if (evidence.raw_records_sent > 0) return { key, label: "Raw records sent", tone: "fail", detail: `${evidence.raw_records_sent} accepted payloads carried raw records.` };
  if (tests && tests.passed < tests.total) return { key, label: "Security tests failing", tone: "fail", detail: `${tests.passed}/${tests.total} attack tests rejected · ${tests.run}` };
  if (!tests || !evidence.payload_validation_logged || !evidence.raw_records_basis.startsWith("verified")) {
    return { key, label: "Payload checks not recorded", tone: "warn", detail: "No complete payload validation evidence was found." };
  }
  return { key, label: "Payload checks verified", tone: "pass", detail: `Format validation of every accepted payload. ${tests.passed}/${tests.total} attack tests rejected · ${tests.run}` };
}

function secureAggregation(evidence) {
  if (!evidence) return unavailable("secure-aggregation", "Secure aggregation");
  const key = "secure-aggregation";
  if (evidence.secure_aggregation === "Implemented (opt-in)") {
    // Neutral, not green: it is available but off by default.
    const used = evidence.secure_aggregation_in_official_runs ? "Used" : "Not used";
    return { key, label: "Secure aggregation opt-in", tone: "neutral", detail: `Tested and available. ${used} in the reported runs.` };
  }
  if (evidence.secure_aggregation === "Test failed") return { key, label: "Secure aggregation test failed", tone: "fail", detail: "The recorded secure aggregation test did not pass." };
  return { key, label: "Secure aggregation not implemented", tone: "neutral", detail: "No secure aggregation test evidence was found." };
}

export function securityIndicators(security, evidence) {
  return [tls(security), hmac(security), payload(evidence), secureAggregation(evidence)];
}
