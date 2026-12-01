"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  engine,
  numeric,
  percent,
  type Prediction,
  type ReplayUnit,
  type Report,
  type UnitRecord,
} from "@/lib/types";
import turbofan from "./assets/turbofan.webp";
import { Icon } from "@/components/Icon";
import {
  MetricsStrip,
  SensorPanel,
  WarningsPanel,
  Explanation,
  LifePanel,
} from "@/components/Telemetry";
import { Experiments } from "@/components/Experiments";

type Tab = "Monitor" | "Fleet" | "Experiments";
const tabs = [
  { name: "Monitor" as Tab, icon: "wave" as const },
  { name: "Fleet" as Tab, icon: "stack" as const },
  { name: "Experiments" as Tab, icon: "compare" as const },
];
const message = (e: unknown) =>
  e instanceof Error ? e.message : "Request failed";

function mergeEvents(existing: Prediction[], incoming: Prediction[]) {
  if (!incoming.length) return existing;
  // The ledger is immutable. An idle poll returns the same last cycle.
  if (incoming.length === 1 && incoming[0].cycle === existing.at(-1)?.cycle) {
    return existing;
  }
  const byCycle = new Map([...existing, ...incoming].map((p) => [p.cycle, p]));
  return Array.from(byCycle.values())
    .sort((a, b) => a.cycle - b.cycle)
    .slice(-500);
}

function Flag({ row }: { row?: Prediction }) {
  return (
    <span className={"flag " + (!row ? "idle" : row.alert ? "warn" : "ok")}>
      <i />
      {!row ? "Awaiting readings" : row.alert ? "Alert active" : "Monitoring"}
    </span>
  );
}

export default function Console() {
  const [tab, setTab] = useState<Tab>("Monitor");
  const [unit, setUnit] = useState<number | null>(null);
  const [fleet, setFleet] = useState<UnitRecord[]>([]);
  const [sources, setSources] = useState<ReplayUnit[]>([]);
  const [rows, setRows] = useState<Prediction[]>([]);
  const [report, setReport] = useState<Report | null>(null);
  const [version, setVersion] = useState("");
  const [online, setOnline] = useState<boolean | null>(null);
  const [loading, setLoading] = useState(true);
  const [historyPending, setHistoryPending] = useState(false);
  const [error, setError] = useState("");
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const [fleetFilter, setFleetFilter] = useState<"all" | "alerts">("all");
  const [stepSize, setStepSize] = useState(5);
  const [reload, setReload] = useState(0);
  const replayLock = useRef(false);
  const selected = useRef<number | null>(null);
  useEffect(() => {
    const ctl = new AbortController();
    setLoading(true);
    setError("");
    const q = <T,>(path: string) => api<T>(path, "GET", ctl.signal);
    Promise.allSettled([
      q<{ status: string; model_version: string }>("health"),
      q<{ units: UnitRecord[] }>("units"),
      q<{ units: ReplayUnit[] }>("replay"),
      q<{ report: Report }>("models"),
    ]).then(([health, units, replay, models]) => {
      if (ctl.signal.aborted) return;
      setOnline(health.status === "fulfilled" && health.value.status === "ok");
      if (health.status === "fulfilled") setVersion(health.value.model_version);
      const current = units.status === "fulfilled" ? units.value.units : [];
      const available = replay.status === "fulfilled" ? replay.value.units : [];
      setFleet(current);
      setSources(available);
      const ids = [
        ...new Set([...current, ...available].map((u) => u.unit)),
      ].sort((a, b) => a - b);
      const examples =
        models.status === "fulfilled"
          ? models.value.report.signature?.examples
          : undefined;
      const exampleId = Array.isArray(examples) ? examples[0]?.unit : undefined;
      const featured = current.find((u) => u.unit === exampleId);
      setUnit((old) =>
        old !== null && ids.includes(old)
          ? old
          : (featured?.unit ?? current[0]?.unit ?? ids[0] ?? null),
      );
      setReport(models.status === "fulfilled" ? models.value.report : null);
      const failures = [health, units, replay, models].filter(
        (x) => x.status === "rejected",
      );
      if (failures.length) setError(message(failures[0].reason));
      setLoading(false);
    });
    return () => ctl.abort();
  }, [reload]);

  useEffect(() => {
    selected.current = unit;
    setRows([]);
    setPlaying(false);
    if (unit === null || tab !== "Monitor") {
      setHistoryPending(false);
      return;
    }
    const ctl = new AbortController();
    setHistoryPending(true);
    let latestCycle = 0;
    let fetching = false;
    async function refresh() {
      if (fetching) return;
      fetching = true;
      try {
        let result = await api<{ history: Prediction[] }>(
          "history/" + unit + "?limit=" + (latestCycle ? 1 : 500),
          "GET",
          ctl.signal,
        );
        const lastCycle = result.history.at(-1)?.cycle ?? 0;
        if (latestCycle && lastCycle > latestCycle + 1) {
          result = await api<{ history: Prediction[] }>(
            "history/" +
              unit +
              "?limit=" +
              Math.min(500, lastCycle - latestCycle + 1),
            "GET",
            ctl.signal,
          );
        }
        latestCycle = result.history.at(-1)?.cycle ?? latestCycle;
        if (!ctl.signal.aborted)
          setRows((old) => mergeEvents(old, result.history));
      } catch (e) {
        if (!ctl.signal.aborted) setError(message(e));
      } finally {
        fetching = false;
        if (!ctl.signal.aborted) setHistoryPending(false);
      }
    }
    void refresh();
    const timer = setInterval(() => {
      if (!document.hidden && !replayLock.current) void refresh();
    }, 5000);
    return () => {
      ctl.abort();
      clearInterval(timer);
    };
  }, [unit, reload, tab]);

  useEffect(() => {
    if (tab !== "Fleet") return;
    const ctl = new AbortController();
    async function refreshFleet() {
      try {
        const result = await api<{ units: UnitRecord[] }>(
          "units",
          "GET",
          ctl.signal,
        );
        if (!ctl.signal.aborted) setFleet(result.units);
      } catch (e) {
        if (!ctl.signal.aborted) setError(message(e));
      }
    }
    void refreshFleet();
    const timer = setInterval(() => {
      if (!document.hidden) void refreshFleet();
    }, 5000);
    return () => {
      ctl.abort();
      clearInterval(timer);
    };
  }, [tab]);

  const advance = useCallback(
    async (count: number) => {
      if (unit === null || replayLock.current) return;
      replayLock.current = true;
      setBusy(true);
      setError("");
      try {
        const result = await api<{ events: Prediction[]; done: boolean }>(
          "replay/" + unit + "/next?count=" + count,
          "POST",
        );
        if (selected.current === unit)
          setRows((old) => mergeEvents(old, result.events));
        const last = result.events.at(-1);
        if (last)
          setFleet((old) =>
            [
              ...old.filter((x) => x.unit !== unit),
              { unit, latest: last },
            ].sort((a, b) => a.unit - b.unit),
          );
        if (result.done || !last) setPlaying(false);
      } catch (e) {
        setPlaying(false);
        setError(message(e));
      } finally {
        replayLock.current = false;
        setBusy(false);
      }
    },
    [unit],
  );
  useEffect(() => {
    if (!playing || busy) return;
    const timer = setTimeout(() => {
      void advance(stepSize);
    }, 650);
    return () => clearTimeout(timer);
  }, [playing, busy, advance, stepSize]);

  const changeTab = (next: Tab) => {
    setPlaying(false);
    setTab(next);
  };
  const choose = (id: number) => {
    selected.current = id;
    setPlaying(false);
    if (id !== unit) setRows([]);
    setUnit(id);
  };
  const unitIds = [...new Set([...fleet, ...sources].map((u) => u.unit))].sort(
    (a, b) => a - b,
  );
  const source = sources.find((s) => s.unit === unit);
  const row = rows.at(-1);
  const done = !!source && !!row && row.cycle >= source.last_cycle;
  const canReplay = online && !!source && !done && !historyPending && !loading;
  const progress =
    source && row
      ? Math.min(
          100,
          Math.max(
            0,
            (100 * (row.cycle - source.first_cycle + 1)) /
              (source.last_cycle - source.first_cycle + 1),
          ),
        )
      : 0;
  const alerts = fleet.filter((f) => f.latest.alert).length;
  const visibleFleet = fleet
    .filter((f) => fleetFilter === "all" || f.latest.alert)
    .sort(
      (a, b) =>
        Number(b.latest.alert) - Number(a.latest.alert) || a.unit - b.unit,
    );
  const detectors = row
    ? [
        { label: "Joint anomaly", active: row.anomaly },
        { label: "Failure risk", active: row.risk >= row.risk_threshold },
        { label: "Individual sensors", active: row.baseline_alert },
      ]
    : [];
  return (
    <>
      <header className="topbar">
        <div className="appbar">
          <a className="brand" href="./" aria-label="DriftSense AI home">
            <span className="brand-mark">
              <Icon name="turbine" size={28} />
            </span>
            DriftSense<span className="brand-ai">AI</span>
          </a>
          <nav aria-label="Console views">
            {tabs.map((t) => (
              <button
                className={tab === t.name ? "nav active" : "nav"}
                aria-current={tab === t.name ? "page" : undefined}
                key={t.name}
                onClick={() => changeTab(t.name)}
              >
                <Icon name={t.icon} size={16} />
                {t.name}
              </button>
            ))}
          </nav>
          <div className="connection">
            <i className={online ? "on" : ""} />
            {online === null
              ? "Connecting"
              : online
                ? "API online"
                : "API offline"}
          </div>
        </div>
      </header>
      <main>
        <div className="page-heading">
          <div>
            <h1>
              {tab === "Monitor"
                ? "Engine health monitor"
                : tab === "Fleet"
                  ? "Fleet overview"
                  : "Model experiments"}
            </h1>
            <p>
              {tab === "Monitor"
                ? "Turbofan diagnostics, early warnings and remaining life."
                : tab === "Fleet"
                  ? "Latest stored predictions across monitored engines."
                  : "Compare predictive models on held-out engine histories."}
            </p>
          </div>
          <div className="heading-actions">
            <button
              className="icon-button"
              title="Refresh dashboard"
              aria-label="Refresh dashboard"
              disabled={busy || loading}
              onClick={() => {
                setPlaying(false);
                setReload((v) => v + 1);
              }}
            >
              <Icon name="repeat" size={17} />
            </button>
            {tab === "Monitor" && (
              <label className="engine-select">
                <Icon name="turbine" size={17} />
                <select
                  aria-label="Select equipment"
                  disabled={busy || !unitIds.length}
                  value={unit ?? ""}
                  onChange={(e) => choose(+e.target.value)}
                >
                  {!unitIds.length && <option value="">No equipment</option>}
                  {unitIds.map((id) => (
                    <option key={id} value={id}>
                      {engine(id)}
                    </option>
                  ))}
                </select>
                <Icon name="chevron" size={14} />
              </label>
            )}
          </div>
        </div>
        {error && (
          <div className="error" role="alert">
            <Icon name="info" size={17} />
            <span>{error}.</span>
            <button
              onClick={() => {
                setPlaying(false);
                setReload((v) => v + 1);
              }}
            >
              Retry
            </button>
          </div>
        )}
        {tab === "Monitor" && (
          <>
            <div className="monitor-overview">
              <section className="engine-hero" aria-label="Selected turbofan">
                <div
                  className="engine-art"
                  aria-hidden="true"
                  style={{ backgroundImage: `url(${turbofan.src})` }}
                />
                <div className="asset-info">
                  <span className="asset-tag">
                    <i />
                    SELECTED TURBOFAN
                  </span>
                  <h2>
                    {unit !== null
                      ? engine(unit)
                      : loading
                        ? "Loading engine…"
                        : "No engine selected"}
                  </h2>
                  <div className="dataset">
                    {report?.dataset || "NASA C-MAPSS FD001"}
                  </div>
                  <div className="asset-status">
                    <Flag row={row} />
                    <span className="asset-channels">21 sensor channels</span>
                  </div>
                </div>
              </section>
              <section className="panel replay">
                <div className="replay-heading">
                  <h2>
                    <Icon name="play" size={16} />
                    Historical replay
                  </h2>
                  <span className="replay-status">
                    {playing
                      ? "Playing"
                      : done
                        ? "Complete"
                        : row
                          ? "Paused"
                          : "Standby"}
                  </span>
                </div>
                <div className="replay-numbers">
                  <span>Cycle position</span>
                  <b>
                    {row?.cycle ?? (source && !historyPending ? 0 : "—")}{" "}
                    <em>/</em> {source?.last_cycle ?? "—"}
                  </b>
                </div>
                <div className="progress">
                  <i style={{ width: progress + "%" }} />
                </div>
                <div className="replay-actions">
                  <button
                    className="play"
                    disabled={!canReplay || (!playing && busy)}
                    onClick={() => setPlaying((v) => !v)}
                  >
                    <Icon name={playing ? "pause" : "play"} size={14} />
                    {playing ? "Pause" : done ? "Complete" : "Play"}
                  </button>
                  <button
                    className="step"
                    disabled={!canReplay || playing || busy}
                    onClick={() => void advance(1)}
                  >
                    <Icon name="step" size={15} />
                    Step
                  </button>
                  <select
                    className="step-size"
                    aria-label="Cycles per playback update"
                    value={stepSize}
                    onChange={(e) => setStepSize(+e.target.value)}
                  >
                    {[1, 5, 10].map((n) => (
                      <option key={n} value={n}>
                        {n} {n === 1 ? "cycle" : "cycles"}/update
                      </option>
                    ))}
                  </select>
                </div>
                {!loading && !source && (
                  <p>No replay source for this engine.</p>
                )}
              </section>
            </div>
            <MetricsStrip
              row={row}
              history={rows}
              horizon={report?.horizon_cycles ?? 30}
            />
            <div className="board-grid">
              <div className="column">
                <SensorPanel history={rows} />
                <div id="warning-timeline" tabIndex={-1}>
                  <WarningsPanel history={rows} />
                </div>
                <LifePanel history={rows} />
              </div>
              <div className="column">
                <section className="panel assessment">
                  <div className="panel-head">
                    <div>
                      <h2>Condition assessment</h2>
                      <p>
                        {row
                          ? `Detection rules at cycle ${row.cycle}`
                          : "Waiting for a scored cycle"}
                      </p>
                    </div>
                    <span className="panel-icon">
                      <Icon name="target" />
                    </span>
                  </div>
                  {detectors.map((d) => (
                    <div className="rule" key={d.label}>
                      <span>{d.label}</span>
                      <b className={d.active ? "warning" : "nominal"}>
                        <i />
                        {d.active ? "Triggered" : "In range"}
                      </b>
                    </div>
                  ))}
                  {row && (
                    <a className="review-link" href="#warning-timeline">
                      View warning timeline <Icon name="arrow" size={14} />
                    </a>
                  )}
                </section>
                <Explanation row={row} />
                <section className="panel conditions">
                  <div className="panel-head">
                    <div>
                      <h2>Operating conditions</h2>
                      <p>Settings at the selected engine’s latest cycle</p>
                    </div>
                  </div>
                  {[0, 1, 2].map((n) => (
                    <div className="condition" key={n}>
                      <span>Setting {n + 1}</span>
                      <b>{numeric(row?.settings[n] ?? undefined, 4)}</b>
                    </div>
                  ))}
                </section>
              </div>
            </div>
          </>
        )}
        {tab === "Fleet" && (
          <section className="panel fleet-panel">
            <div className="panel-head">
              <div>
                <h2>Engine roster</h2>
                <p>
                  {fleet.length} {fleet.length === 1 ? "engine" : "engines"}{" "}
                  with stored predictions
                </p>
              </div>
              <span className="panel-icon">
                <Icon name="stack" />
              </span>
            </div>
            <div
              className="fleet-filter"
              role="group"
              aria-label="Filter engine roster"
            >
              <button
                aria-pressed={fleetFilter === "all"}
                onClick={() => setFleetFilter("all")}
              >
                All engines <b>{fleet.length}</b>
              </button>
              <button
                aria-pressed={fleetFilter === "alerts"}
                onClick={() => setFleetFilter("alerts")}
              >
                Active alerts <b>{alerts}</b>
              </button>
            </div>
            {visibleFleet.length ? (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Equipment</th>
                      <th>State</th>
                      <th>Last cycle</th>
                      <th>Failure risk</th>
                      <th>RUL (cycles)</th>
                      <th>
                        <span className="sr">Inspect engine</span>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleFleet.map((f) => (
                      <tr key={f.unit}>
                        <th>{engine(f.unit)}</th>
                        <td>
                          <Flag row={f.latest} />
                        </td>
                        <td data-label="Last cycle">{f.latest.cycle}</td>
                        <td data-label="Failure risk">
                          {percent(f.latest.risk)}
                        </td>
                        <td data-label="RUL (cycles)">
                          {numeric(f.latest.rul)}
                        </td>
                        <td>
                          <button
                            className="icon-button"
                            aria-label={"Inspect " + engine(f.unit)}
                            onClick={() => {
                              choose(f.unit);
                              changeTab("Monitor");
                            }}
                          >
                            <Icon name="arrow" size={16} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="quiet">
                {fleet.length
                  ? "No engines have active alerts."
                  : "Replay an engine in Monitor to see its predictions here."}
              </div>
            )}
          </section>
        )}
        {tab === "Experiments" && <Experiments report={report} />}
        <footer>
          <span>
            <Icon name="stack" size={13} />{" "}
            {report?.dataset || "Predictive maintenance"}
          </span>
          <span>{version ? "Model " + version : "Inference console"}</span>
        </footer>
      </main>
    </>
  );
}
