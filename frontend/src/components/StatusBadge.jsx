const TONE = {
  PASS: "pass",
  FAIL: "fail",
  Active: "pass",
  Candidate: "neutral",
  Implemented: "pass",
  "Not implemented": "warn",
  Enabled: "pass",
  Disabled: "warn",
  Recorded: "pass",
  Present: "pass",
  Available: "pass",
  Verified: "pass",
  Registered: "pass",
  Received: "pass",
  "Privacy violation": "fail",
  Missing: "fail",
  "Rejected as expected": "pass",
  Rejected: "warn",
  "Implemented · used in official run": "pass",
  "Implemented · not used in official run": "neutral",
  "Extension experiment": "warn",
  "Evaluated, not enabled": "neutral",
  "Test failed": "fail",
  "Future work": "neutral",
  "Not recorded": "warn",
  "Keys missing": "warn",
  Fraudulent: "fail",
  Legitimate: "pass",
  Normal: "neutral",
  Anomaly: "warn",
};

export default function StatusBadge({ status }) {
  if (status === null || status === undefined || status === "") {
    return <span className="badge neutral">—</span>;
  }
  const label = typeof status === "boolean" ? (status ? "PASS" : "FAIL") : String(status);
  const tone = TONE[label] ?? "neutral";
  return <span className={`badge ${tone}`}>{label}</span>;
}
