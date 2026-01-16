"use client";
import { useState } from "react";
import { numeric, percent, type Prediction } from "@/lib/types";
import { sensorAxis, sensorLabel } from "@/lib/sensors";
import { Plot, axis } from "./Plot";
import { Icon } from "./Icon";

const colors = {
  green: "#008a91",
  blue: "#7854cf",
  amber: "#ac570b",
};
const sensorIds = Array.from({ length: 21 }, (_, i) => i + 1);
const line = (
  x: number[],
  y: (number | null)[],
  name: string,
  color: string,
) => ({
  x,
  y,
  name,
  type: "scatter",
  mode: x.length === 1 ? "markers" : "lines",
  line: { color, width: 2 },
  marker: { size: 6, color },
  hovertemplate: "%{y:.3f}<extra>" + name + "</extra>",
  connectgaps: false,
});

export function EmptyPlot({
  text,
  icon = "wave",
}: {
  text: string;
  icon?: "wave" | "clock" | "signal";
}) {
  return (
    <div className="empty-plot">
      <span className="empty-icon">
        <Icon name={icon} size={24} />
      </span>
      <span>{text}</span>
    </div>
  );
}

export function SensorPanel({ history }: { history: Prediction[] }) {
  const [first, setFirst] = useState(7);
  const [second, setSecond] = useState(12);
  const [span, setSpan] = useState(60);
  const secondVisible = second > 0 && first !== second;
  const visible = span ? history.slice(-span) : history;
  const cycles = visible.map((p) => p.cycle);
  const latest = history.at(-1);
  const traces = [
    line(
      cycles,
      visible.map((p) => p.sensors[first - 1]),
      "S" + first,
      colors.green,
    ),
  ];
  const data: object[] = [...traces];
  if (secondVisible)
    data.push({
      ...line(
        cycles,
        visible.map((p) => p.sensors[second - 1]),
        "S" + second,
        colors.blue,
      ),
      yaxis: "y2",
    });
  return (
    <section className="panel telemetry">
      <div className="panel-head">
        <div>
          <h2>Sensor telemetry</h2>
          <p>Recorded turbofan sensor readings by operating cycle</p>
        </div>
        <div
          className="chart-window"
          role="group"
          aria-label="Telemetry time range"
        >
          {[30, 60, 0].map((size) => (
            <button
              key={size}
              type="button"
              className={span === size ? "active" : ""}
              aria-pressed={span === size}
              aria-label={size ? `Last ${size} cycles` : "All loaded cycles"}
              onClick={() => setSpan(size)}
            >
              {size || "All"}
            </button>
          ))}
        </div>
      </div>
      <div className="traces">
        <label className="trace">
          <span
            className="trace-dot green"
            style={{ background: colors.green }}
          />
          <select
            aria-label="Left axis sensor"
            value={first}
            onChange={(e) => setFirst(+e.target.value)}
          >
            {sensorIds.map((id) => (
              <option key={id} value={id}>
                {sensorLabel(id)}
              </option>
            ))}
          </select>
          <b>{numeric(latest?.sensors[first - 1] ?? undefined, 3)}</b>
        </label>
        <label className="trace">
          <span
            className="trace-dot blue"
            style={{ background: colors.blue }}
          />
          <select
            aria-label="Right axis sensor"
            value={second}
            onChange={(e) => setSecond(+e.target.value)}
          >
            <option value={0}>No overlay</option>
            {sensorIds.map((id) => (
              <option key={id} value={id}>
                {sensorLabel(id)}
              </option>
            ))}
          </select>
          {secondVisible && (
            <b>{numeric(latest?.sensors[second - 1] ?? undefined, 3)}</b>
          )}
        </label>
      </div>
      {latest ? (
        <Plot
          title={`${sensorLabel(first)}${secondVisible ? " and " + sensorLabel(second) : ""}, cycles ${cycles[0]} through ${cycles.at(-1)}`}
          data={data}
          layout={{
            yaxis: {
              ...axis,
              title: {
                text: sensorAxis(first),
                font: { color: colors.green, size: 11 },
              },
            },
            yaxis2: {
              ...axis,
              overlaying: "y",
              side: "right",
              visible: secondVisible,
              showgrid: false,
              title: {
                text: sensorAxis(second),
                font: { color: colors.blue, size: 11 },
              },
            },
            margin: { l: 52, r: secondVisible ? 55 : 18, t: 12, b: 44 },
          }}
        />
      ) : (
        <EmptyPlot text="Replay a cycle to see its sensor readings." />
      )}
      <div className="panel-foot">
        <span>
          Next-cycle forecast · S{first}
          {latest ? ` at cycle ${latest.cycle + 1}` : ""}
        </span>
        <b>{numeric(latest?.forecast?.["s" + first], 3)}</b>
      </div>
    </section>
  );
}

export function WarningsPanel({ history }: { history: Prediction[] }) {
  const latest = history.at(-1);
  const cycles = history.map((p) => p.cycle);
  const methods = [
    {
      label: "Joint",
      name: "Joint sensor warning",
      field: "anomaly" as const,
      color: colors.amber,
    },
    {
      label: "Individual",
      name: "Individual sensor warning",
      field: "baseline_alert" as const,
      color: colors.green,
    },
    {
      label: "Risk",
      name: "Failure risk threshold",
      field: "alert" as const,
      color: colors.blue,
    },
  ];
  const data = methods.flatMap((m, index) => {
    const asserted = history.filter((p) =>
      m.field === "alert" ? p.risk >= p.risk_threshold : p[m.field],
    );
    return [
      {
        type: "scatter",
        x: cycles,
        y: cycles.map(() => index),
        mode: "lines",
        line: { color: "#d7e2ed", width: 1 },
        hoverinfo: "skip",
        showlegend: false,
      },
      {
        type: "scatter",
        x: asserted.map((p) => p.cycle),
        y: asserted.map(() => index),
        name: m.name,
        mode: "markers",
        marker: { color: m.color, size: 8, symbol: "square" },
        hovertemplate: m.name + " · cycle %{x}<extra></extra>",
      },
    ];
  });
  const inBand = history.filter((p) => p.anomaly && !p.baseline_alert);
  const evidence = inBand.at(-1);
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2>Warning timeline</h2>
          <p>Cycles flagged by each monitoring rule</p>
        </div>
        <span className="panel-icon">
          <Icon name="signal" />
        </span>
      </div>
      {latest ? (
        <Plot
          title="Multivariate, univariate and supervised risk warnings"
          height={176}
          data={data}
          layout={{
            yaxis: {
              ...axis,
              range: [-0.5, 2.5],
              tickvals: [0, 1, 2],
              ticktext: methods.map((m) => m.label),
              showgrid: false,
              fixedrange: true,
            },
            margin: { l: 74, r: 20, t: 15, b: 36 },
            hovermode: "closest",
          }}
        />
      ) : (
        <EmptyPlot
          text="Warning events appear as cycles are replayed."
          icon="signal"
        />
      )}
      <div className="panel-foot">
        <span>Joint warnings within individual limits</span>
        <b>{latest ? inBand.length : "—"}</b>
      </div>
      {evidence && (
        <div className="signature-detail">
          <strong>Latest joint-only warning · cycle {evidence.cycle}</strong>
          <dl>
            <div>
              <dt>Joint score / threshold</dt>
              <dd>
                {numeric(evidence.anomaly_score, 2)} /{" "}
                {numeric(evidence.anomaly_threshold, 2)}
              </dd>
            </div>
            <div>
              <dt>Largest sensor |z| / threshold</dt>
              <dd>
                {numeric(evidence.baseline_score, 2)} /{" "}
                {numeric(evidence.baseline_threshold, 2)}
              </dd>
            </div>
          </dl>
        </div>
      )}
    </section>
  );
}

export function LifePanel({ history }: { history: Prediction[] }) {
  const cycles = history.map((p) => p.cycle);
  const data = [
    {
      ...line(
        cycles,
        history.map((p) => p.rul_upper),
        "Upper bound",
        "transparent",
      ),
      hoverinfo: "skip",
    },
    {
      ...line(
        cycles,
        history.map((p) => p.rul_lower),
        "Lower bound",
        "transparent",
      ),
      fill: "tonexty",
      fillcolor: "rgba(113,83,204,.16)",
    },
    line(
      cycles,
      history.map((p) => p.rul),
      "Life estimate",
      colors.blue,
    ),
  ];
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2>Remaining useful life</h2>
          <p>Shaded band shows the calibrated prediction interval</p>
        </div>
        <span className="panel-icon">
          <Icon name="clock" />
        </span>
      </div>
      {history.length ? (
        <Plot
          title="Predicted remaining useful life with uncertainty bounds"
          height={195}
          data={data}
          layout={{
            yaxis: { ...axis, rangemode: "tozero", title: { text: "Cycles" } },
          }}
        />
      ) : (
        <EmptyPlot
          text="Replay an engine to track its life estimate."
          icon="clock"
        />
      )}
    </section>
  );
}

export function Explanation({ row }: { row?: Prediction }) {
  const contributions = Object.entries(row?.explanation || {})
    .filter(([, n]) => Number.isFinite(n))
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 5);
  const peak = Math.max(...contributions.map(([, n]) => Math.abs(n)), 1e-8);
  return (
    <section className="panel explain">
      <div className="panel-head">
        <div>
          <h2>Prediction drivers</h2>
          <p>Sensor SHAP contributions to estimated life</p>
        </div>
        <span className="panel-icon">
          <Icon name="compare" />
        </span>
      </div>
      {contributions.length ? (
        <div className="drivers">
          {contributions.map(([name, n]) => (
            <div className="driver" key={name}>
              <span title={sensorLabel(Number(name.slice(1)))}>
                {name.toUpperCase()}
              </span>
              <div className="driver-axis">
                <i
                  className={n >= 0 ? "positive" : "negative"}
                  style={{ width: (Math.abs(n) / peak) * 49 + "%" }}
                />
              </div>
              <b>
                {n >= 0 ? "+" : ""}
                {numeric(n, 2)}
              </b>
            </div>
          ))}
          <div className="driver-labels">
            <span>Shorter life</span>
            <span>Longer life</span>
          </div>
        </div>
      ) : (
        <div className="quiet">
          {row
            ? "No sensor contributions returned for this prediction."
            : "Explanations appear with the first prediction."}
        </div>
      )}
      <div className="panel-foot muted">
        Effects are measured in cycles and describe the model. They do not
        establish fault causes.
      </div>
    </section>
  );
}

function Sparkline({ values, color }: { values: number[]; color: string }) {
  if (values.length < 2) return null;
  const low = Math.min(...values);
  const range = Math.max(...values) - low;
  const points = values
    .map((n, i) => {
      const x = 2 + (i / (values.length - 1)) * 58;
      const y = range ? 22 - ((n - low) / range) * 18 : 13;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg
      className="metric-spark"
      width="62"
      height="26"
      viewBox="0 0 62 26"
      aria-hidden="true"
    >
      <polygon points={`2,25 ${points} 60,25`} fill={color} opacity=".11" />
      <polyline
        points={points}
        fill="none"
        stroke={color}
        strokeWidth="1.7"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function MetricsStrip({
  row,
  horizon,
  history = [],
}: {
  row?: Prediction;
  horizon: number;
  history?: Prediction[];
}) {
  const items = [
    {
      label: "Remaining life",
      value: numeric(row?.rul),
      unit: "cycles",
      sub: row
        ? (row.interval_coverage
            ? numeric(100 * row.interval_coverage, 0) + "% interval "
            : "Interval ") +
          numeric(row.rul_lower) +
          "–" +
          numeric(row.rul_upper) +
          " cycles"
        : "Calibrated prediction interval",
      icon: "clock" as const,
      series: "rul" as const,
      color: colors.blue,
    },
    {
      label: "Failure risk",
      value: percent(row?.risk),
      sub: "Within " + (row?.risk_horizon ?? horizon) + " cycles",
      icon: "gauge" as const,
      series: "risk" as const,
      color: "#3177c5",
    },
    {
      label: "Anomaly score",
      value: numeric(row?.anomaly_score, 2),
      sub: row
        ? row.anomaly
          ? "Joint threshold exceeded"
          : "Within joint threshold"
        : "Multivariate distance",
      icon: "signal" as const,
      series: "anomaly_score" as const,
      color: row?.anomaly ? colors.amber : colors.green,
    },
    {
      label: "Current cycle",
      value: numeric(row?.cycle, 0),
      sub: row ? "Last stored reading" : "Awaiting sensor input",
      icon: "repeat" as const,
      series: "cycle" as const,
      color: colors.green,
    },
  ];
  return (
    <div className="metrics">
      {items.map((m) => (
        <div className={`metric metric-${m.series}`} key={m.label}>
          <div className="metric-label">
            <Icon name={m.icon} size={15} />
            {m.label}
          </div>
          <div className="metric-value">
            {m.value}
            {m.unit && !!row && <small>{m.unit}</small>}
            <Sparkline
              values={history.slice(-30).map((entry) => entry[m.series])}
              color={m.color}
            />
          </div>
          <div className="metric-note">{m.sub}</div>
        </div>
      ))}
    </div>
  );
}
