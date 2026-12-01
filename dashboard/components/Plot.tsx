"use client";
import { useEffect, useRef, useState } from "react";

type PlotProps = {
  data: object[];
  layout?: Record<string, unknown>;
  title: string;
  height?: number;
};
export const axis = {
  automargin: true,
  showgrid: true,
  gridcolor: "#e0e9f1",
  zeroline: false,
  tickfont: { size: 11, color: "#4c6174" },
  nticks: 6,
  fixedrange: false,
};
export function Plot({ data, layout, title, height = 240 }: PlotProps) {
  const host = useRef<HTMLDivElement>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let active = true;
    const element = host.current;
    if (!element) return;
    let resize: ResizeObserver | undefined;
    import("plotly.js-basic-dist-min")
      .then(async ({ default: plotly }) => {
        if (!active) return;
        await plotly.react(
          element,
          data,
          {
            autosize: true,
            height,
            margin: { l: 46, r: 16, t: 12, b: 40 },
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            showlegend: false,
            hoverlabel: {
              bgcolor: "#ffffff",
              bordercolor: "#b6c8da",
              font: { color: "#1a354c" },
            },
            hovermode: "x unified",
            font: {
              family: "Inter, Arial, sans-serif",
              color: "#283d50",
              size: 11,
            },
            xaxis: {
              ...axis,
              title: { text: "Operating cycle", font: { size: 11 } },
              showgrid: false,
            },
            yaxis: { ...axis },
            ...layout,
          },
          { displayModeBar: false, responsive: true, scrollZoom: false },
        );
        if (!active) return;
        setError(false);
        resize = new ResizeObserver(() => {
          if (element.isConnected)
            void plotly.Plots.resize(element).catch(() => {});
        });
        resize.observe(element);
      })
      .catch(() => {
        if (active) setError(true);
      });
    return () => {
      active = false;
      resize?.disconnect();
    };
  }, [data, layout, height]);
  useEffect(() => {
    const element = host.current;
    return () => {
      if (element)
        void import("plotly.js-basic-dist-min").then(({ default: p }) =>
          p.purge(element),
        );
    };
  }, []);
  return (
    <div
      className="plot-shell"
      role="img"
      aria-label={title}
      style={{ minHeight: height }}
    >
      <div className="plot-host" ref={host} />
      {error && (
        <div className="plot-failure">Chart could not be rendered.</div>
      )}
    </div>
  );
}
