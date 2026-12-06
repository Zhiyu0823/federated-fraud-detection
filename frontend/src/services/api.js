// Thin client for the FastAPI backend. Every page loads data through
// these functions, so loading/error handling lives in one place.

const BASE_URL = "/api";

export class ApiError extends Error {
  constructor(message, status, body = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    // True when the backend could not be reached at all (shown by ErrorBanner).
    this.connection = message === BACKEND_DOWN_MESSAGE;
    // Upload validation errors also carry a short heading and summary.
    this.title = body?.error_title ?? null;
    this.summary = body?.error_summary ?? null;
  }
}

const BACKEND_DOWN_MESSAGE =
  "Unable to connect to the backend service. Please ensure the service is running and try again.";
const DEFAULT_TIMEOUT_MS = 30000;

// Every request has a timeout, so a hung or crashed backend always ends
// in an error message instead of an endless loading state. Pass `signal`
// to let the caller cancel the request as well.
async function request(
  path,
  { timeoutMs = DEFAULT_TIMEOUT_MS, signal, responseType = "json", ...options } = {},
) {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onCancel = () => controller.abort();
  signal?.addEventListener("abort", onCancel);

  let response;
  let body = null;
  try {
    response = await fetch(`${BASE_URL}${path}`, { ...options, signal: controller.signal });
    if (response.ok && responseType === "blob") {
      body = await response.blob();
    } else {
      // Errors always come back as JSON, even for file downloads.
      try {
        body = await response.json();
      } catch {
        body = null;
      }
    }
  } catch (error) {
    if (timedOut) {
      throw new ApiError(
        `The backend service did not respond within ${Math.round(timeoutMs / 1000)} seconds. ` +
          "Please try again, or use a smaller file.",
        408,
      );
    }
    if (signal?.aborted) throw new ApiError("Request cancelled.", 499);
    throw new ApiError(BACKEND_DOWN_MESSAGE, 0);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onCancel);
  }

  if (!response.ok || (body && body.success === false)) {
    // No JSON body on a 5xx means the Vite proxy answered, not FastAPI:
    // the backend is down or crashed mid-request.
    if (!body && response.status >= 500) throw new ApiError(BACKEND_DOWN_MESSAGE, response.status);
    const message = (body && body.error) || `Request failed (${response.status})`;
    throw new ApiError(message, response.status, body);
  }

  return body;
}

export const api = {
  health: () => request("/health"),
  systemInfo: () => request("/system/info"),
  datasetSummary: () => request("/dataset/summary"),
  // Input features as configured (DATASET in config/config.py).
  datasetSchema: () => request("/dataset/schema"),
  institutions: () => request("/institutions"),
  comparison: () => request("/comparison"),
  experimentValidation: () => request("/experiment/validation"),
  privacySummary: () => request("/privacy/summary"),
  communicationLog: (limit = 200) => request(`/communication-log?limit=${limit}`),
  auditLog: (limit = 200) => request(`/audit-log?limit=${limit}`),
  modelVersions: () => request("/model-versions"),
  federatedHistory: () => request("/federated/history"),
  // bank: the institution whose transactions are scored (its own model when
  // the local Isolation Forest is deployed).
  anomalyScores: (bank = "bank_a") => request(`/anomaly/scores?bank=${bank}`),
  anomalyDetector: (bank = "bank_a") => request(`/anomaly/detector?bank=${bank}`),
  explainLinear: () => request("/explain/linear"),
  securityStatus: () => request("/security/status"),
  trainingConfig: () => request("/training/config"),
  metrics: () => request("/model/metrics"),
  // Evaluation pages: non-IID is the primary setting, IID the controlled baseline.
  evaluationNonIid: () => request("/evaluation/noniid"),
  evaluationIid: () => request("/evaluation/iid-paradigms"),
  evaluationMlp: () => request("/evaluation/mlp"),
  evaluationPrivacy: () => request("/evaluation/privacy"),
  trainingCurves: () => request("/evaluation/training-curves"),
  partitions: () => request("/evaluation/partitions"),
  differentialPrivacy: () => request("/evaluation/dp"),
  evaluationAnomaly: () => request("/evaluation/anomaly"),
  evaluationAnomalyLocal: () => request("/evaluation/anomaly-local"),
  activeModel: () => request("/evaluation/active-model"),
  experimentMetadata: () => request("/evaluation/metadata"),
  // Read-only add-ons: threshold what-if on stored test scores; offline drift simulation.
  thresholdImpact: () => request("/predict/threshold-impact"),
  dataDrift: (bank = "bank_a", scenario = "iid") => request(`/monitoring/drift?bank=${bank}&scenario=${scenario}`, { timeoutMs: 60000 }),
  // mode: "prediction" (labels ignored) or "evaluation" (Class column required).
  predictBatch: (file, mode, signal, bank = "bank_a") => {
    const form = new FormData();
    form.append("file", file);
    // Scoring the full dataset takes ~10 s locally; allow generous headroom.
    return request(`/predict/batch?mode=${mode}&bank=${bank}`, { method: "POST", body: form, timeoutMs: 180000, signal });
  },
  // Same scoring, but every row as a CSV file (the JSON view is capped).
  predictBatchCsv: (file, mode, bank = "bank_a") => {
    const form = new FormData();
    form.append("file", file);
    return request(`/predict/batch?format=csv&mode=${mode}&bank=${bank}`, {
      method: "POST",
      body: form,
      timeoutMs: 180000,
      responseType: "blob",
    });
  },
  testTransaction: (kind, bank = "bank_a") => request(`/predict/test-transaction?kind=${kind}&bank=${bank}`),
  // Header-only CSV in the model's column order, built by the backend.
  templateUrl: (mode) => `${BASE_URL}/predict/template?mode=${mode}`,
};
