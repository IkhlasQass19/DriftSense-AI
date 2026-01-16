export type Prediction = {
  unit: number;
  cycle: number;
  settings: (number | null)[];
  sensors: (number | null)[];
  risk: number;
  rul: number;
  rul_lower: number;
  rul_upper: number;
  anomaly_score: number;
  anomaly: boolean;
  baseline_alert: boolean;
  baseline_score?: number;
  baseline_threshold?: number;
  anomaly_threshold?: number;
  risk_horizon?: number;
  interval_coverage?: number;
  alert: boolean;
  risk_threshold: number;
  forecast: Record<string, number>;
  explanation: Record<string, number>;
  explanation_base?: number;
  explanation_context?: number;
  model_version: string;
};

export type UnitRecord = { unit: number; latest: Prediction };
export type ReplayUnit = {
  unit: number;
  cycles: number;
  first_cycle: number;
  last_cycle: number;
};
export type Metrics = {
  label?: string;
  task?: string;
  precision?: number;
  recall?: number;
  f1?: number;
  pr_auc?: number;
  false_alarm_rate?: number;
  median_lead_cycles?: number;
  detected_units?: number;
  failure_units?: number;
  mae?: number;
  rmse?: number;
  normalized_mae?: number;
  normalized_rmse?: number;
  per_sensor?: Record<string, { mae: number; rmse: number }>;
  sensor_metrics_native_units?: Record<string, { mae: number; rmse: number }>;
};
export type Report = {
  dataset?: string;
  horizon_cycles?: number;
  models?: Record<string, Metrics>;
  explanations?: {
    sample_rows?: number;
    mean_absolute_grouped_sensor_shap?: Record<string, number>;
  };
  signature?: Record<string, unknown>;
};

export const percent = (value?: number) =>
  Number.isFinite(value) ? ((value as number) * 100).toFixed(1) + "%" : "—";
export const numeric = (value?: number, digits = 1) =>
  Number.isFinite(value)
    ? (value as number).toLocaleString("en-US", {
        maximumFractionDigits: digits,
      })
    : "—";
export const engine = (id: number) => "Engine " + String(id).padStart(3, "0");

export async function api<T>(
  path: string,
  method = "GET",
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch("/api/" + path, {
    cache: "no-store",
    method,
    signal,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(
      typeof error.detail === "string"
        ? error.detail
        : "Request failed (" + response.status + ")",
    );
  }
  return response.json();
}
