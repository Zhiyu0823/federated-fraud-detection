// Thin client for the FastAPI backend. Every page loads data through
// these functions, so loading/error handling lives in one place.

const BASE_URL = "/api";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${BASE_URL}${path}`, options);
  } catch {
    throw new ApiError(
      "Cannot reach the backend. Start it with: uvicorn src.api.main:app --port 8000",
      0,
    );
  }

  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok || (body && body.success === false)) {
    const message = (body && body.error) || `Request failed (${response.status})`;
    throw new ApiError(message, response.status);
  }

  return body;
}

export const api = {
  health: () => request("/health"),
  systemInfo: () => request("/system/info"),
  datasetSummary: () => request("/dataset/summary"),
  institutions: () => request("/institutions"),
  comparison: () => request("/comparison"),
  experimentValidation: () => request("/experiment/validation"),
  privacySummary: () => request("/privacy/summary"),
  communicationLog: (limit = 200) => request(`/communication-log?limit=${limit}`),
  auditLog: (limit = 200) => request(`/audit-log?limit=${limit}`),
  modelVersions: () => request("/model-versions"),
  federatedHistory: () => request("/federated/history"),
  anomalyScores: () => request("/anomaly/scores"),
  explainLinear: () => request("/explain/linear"),
  securityStatus: () => request("/security/status"),
  trainingConfig: () => request("/training/config"),
  metrics: () => request("/model/metrics"),
  scenarios: () => request("/scenarios"),
  scenarioConvergence: () => request("/scenarios/convergence"),
  scenarioDetail: (mode) => request(`/scenarios/${mode}`),
  predictBatch: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/predict/batch", { method: "POST", body: form });
  },
};
