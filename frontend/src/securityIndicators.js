// Overview header badges, derived from /security/status and /evaluation/privacy:
// the protections active in the running system. Secure aggregation is opt-in
// and was not used to train the active model, so it is described on the
// Privacy & Security page instead. A missing source or evidence file never
// shows as healthy.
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

function updateAuthentication(security) {
  if (!security) return unavailable("auth", "Update authentication");
  const key = "auth";
  if (security.client_authentication !== "Implemented") {
    return { key, label: "Update authentication keys missing", tone: "fail", detail: "The client key file was not found." };
  }
  const test = security.client_authentication_test;
  if (test.result !== REJECTED) {
    return { key, label: "Update authentication untested", tone: "warn", detail: "HMAC authentication is configured; no wrong-key test is recorded." };
  }
  return { key, label: "Update authentication enabled", tone: "pass", detail: `${security.client_authentication_method}. ${test.evidence}` };
}

function payload(evidence) {
  if (!evidence) return unavailable("payload", "Payload validation");
  const key = "payload";
  const tests = evidence.security_tests;
  if (evidence.raw_records_sent > 0) return { key, label: "Raw records sent", tone: "fail", detail: `${evidence.raw_records_sent} accepted payloads carried raw records.` };
  if (tests && tests.passed < tests.total) return { key, label: "Security tests failing", tone: "fail", detail: `${tests.passed}/${tests.total} attack tests rejected · ${tests.run}` };
  if (!tests || !evidence.payload_validation_logged || !evidence.raw_records_basis.startsWith("verified")) {
    return { key, label: "Payload validation not recorded", tone: "warn", detail: "No complete payload validation evidence was found." };
  }
  return { key, label: "Payload validation active", tone: "pass", detail: `Format validation of every accepted payload. ${tests.passed}/${tests.total} attack tests rejected · ${tests.run}` };
}

export function securityIndicators(security, evidence) {
  return [tls(security), updateAuthentication(security), payload(evidence)];
}
