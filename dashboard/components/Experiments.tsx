import { useState } from "react";
import { numeric, percent, type Metrics, type Report } from "@/lib/types";
import { sensorLabel } from "@/lib/sensors";
import { Icon } from "./Icon";

type Metric = {
  key: keyof Metrics;
  label: string;
  format: (v?: number) => string;
};
const warning: Metric[] = [
  { key: "precision", label: "Precision", format: percent },
  { key: "recall", label: "Recall", format: percent },
  { key: "f1", label: "F1", format: (v) => numeric(v, 3) },
  { key: "pr_auc", label: "PR-AUC (AP)", format: (v) => numeric(v, 3) },
  { key: "false_alarm_rate", label: "False alarm rate", format: percent },
  {
    key: "median_lead_cycles",
    label: "Median lead (cycles)",
    format: (v) => numeric(v, 1),
  },
  {
    key: "detected_units",
    label: "Detected engines",
    format: (v) => numeric(v, 0),
  },
];
const regression: Metric[] = [
  { key: "mae", label: "MAE", format: (v) => numeric(v, 3) },
  { key: "rmse", label: "RMSE", format: (v) => numeric(v, 3) },
];
export function Experiments({ report }: { report: Report | null }) {
  const [sensor, setSensor] = useState("s7");
  const [view, setView] = useState("warning");
  const models = Object.entries(report?.models || {});
  const drivers = Object.entries(
    report?.explanations?.mean_absolute_grouped_sensor_shap || {},
  )
    .sort(([, a], [, b]) => b - a)
    .slice(0, 8);
  const groups = [
    {
      task: "warning",
      name: "Early warning performance",
      tab: "Warning detection",
      hint:
        "Held-out cycles · failure within " +
        (report?.horizon_cycles ?? 30) +
        " cycles · Higher F1 is better",
      columns: warning,
    },
    {
      task: "rul",
      name: "Remaining life error",
      tab: "Remaining life",
      hint: "Error in operating cycles · Lower MAE is better",
      columns: regression,
    },
    {
      task: "forecast",
      name: "One-cycle sensor forecast error",
      tab: "Sensor forecasts",
      hint: "MAE and RMSE use the selected sensor’s units. Normalized errors cover all varying sensors.",
      columns: regression,
    },
  ];
  const available = groups.filter((g) =>
    models.some(([, m]) => m.task === g.task),
  );
  const views = available.map((g) => ({ id: g.task, label: g.tab }));
  if (drivers.length) views.push({ id: "drivers", label: "Sensor importance" });
  const selected = views.some((item) => item.id === view) ? view : views[0]?.id;
  if (!views.length)
    return (
      <section className="panel">
        <div className="panel-head">
          <h2>Model comparison</h2>
          <Icon name="compare" />
        </div>
        <div className="quiet">
          No evaluated models are available. Generate the comparison report and
          refresh the console.
        </div>
      </section>
    );
  return (
    <div className="experiment-list">
      <div
        className="experiment-switch"
        role="group"
        aria-label="Evaluation task"
      >
        {views.map(({ id, label }) => (
          <button
            type="button"
            key={id}
            className={selected === id ? "active" : ""}
            aria-pressed={selected === id}
            onClick={() => setView(id)}
          >
            {label}
          </button>
        ))}
      </div>
      {available
        .filter((g) => g.task === selected)
        .map((g) => {
          const group = models.filter(([, m]) => m.task === g.task);
          const metric = g.task === "warning" ? "f1" : "mae";
          const modelMetrics = (m: Metrics): Metrics | undefined =>
            g.task === "forecast"
              ? (m.per_sensor ?? m.sensor_metrics_native_units)?.[sensor]
              : m;
          const scores = group
            .map(([, m]) => modelMetrics(m)?.[metric])
            .filter(
              (v): v is number => typeof v === "number" && Number.isFinite(v),
            );
          const best =
            g.task === "warning" ? Math.max(...scores) : Math.min(...scores);
          return (
            <section className="panel" key={g.task}>
              <div className="panel-head">
                <div>
                  <h2>{g.name}</h2>
                  <p>{g.hint}</p>
                </div>
                <span className="muted mono">{group.length} models</span>
              </div>
              {g.task === "forecast" && (
                <label className="sensor-picker">
                  Forecast errors for{" "}
                  <select
                    value={sensor}
                    onChange={(e) => setSensor(e.target.value)}
                    aria-label="Forecast comparison sensor"
                  >
                    {Array.from({ length: 21 }, (_, i) => (
                      <option key={i} value={"s" + (i + 1)}>
                        {sensorLabel(i + 1)}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <div className="table-scroll">
                <table aria-label={g.name}>
                  <thead>
                    <tr>
                      <th>Model</th>
                      {g.columns.map((c) => (
                        <th key={c.key}>{c.label}</th>
                      ))}
                      {g.task === "forecast" && (
                        <>
                          <th>Normalized MAE</th>
                          <th>Normalized RMSE</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {group.map(([id, m]) => (
                      <tr key={id}>
                        <th>{m.label || id.replaceAll("_", " ")}</th>
                        {g.columns.map((c) => {
                          const values = modelMetrics(m);
                          const leading =
                            c.key === metric && values?.[metric] === best;
                          return (
                            <td
                              key={c.key}
                              className={leading ? "best-score" : undefined}
                            >
                              {leading && (
                                <span className="sr">
                                  Best {c.label} in this group,{" "}
                                </span>
                              )}
                              {c.format(values?.[c.key] as number | undefined)}
                            </td>
                          );
                        })}
                        {g.task === "forecast" && (
                          <>
                            <td>{numeric(m.normalized_mae, 3)}</td>
                            <td>{numeric(m.normalized_rmse, 3)}</td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          );
        })}
      {selected === "drivers" && (
        <section className="panel">
          <div className="panel-head">
            <div>
              <h2>Global sensor importance</h2>
              <p>
                Mean absolute grouped SHAP contribution to RF remaining life
                over {report?.explanations?.sample_rows} sampled readings
              </p>
            </div>
            <span className="panel-icon">
              <Icon name="compare" />
            </span>
          </div>
          <div className="importance">
            {drivers.map(([name, n]) => (
              <div className="importance-row" key={name}>
                <b title={sensorLabel(Number(name.slice(1)))}>
                  {name.toUpperCase()}
                </b>
                <span>
                  <i
                    style={{ width: (n / (drivers[0][1] || 1)) * 100 + "%" }}
                  />
                </span>
                <em>{numeric(n, 2)} cycles</em>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
