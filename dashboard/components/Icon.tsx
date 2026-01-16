const paths = {
  turbine:
    "M12 2a10 10 0 1 0 .01 0M12 9.6a2.4 2.4 0 1 0 .01 0M12 9.6Q8 6 10 2.4M14 10.6Q15 5.8 18 4.1M14.4 12.8Q19 11.2 21.8 13M13.2 14Q16.5 17.8 15.6 21.3M10.8 14Q8 18.1 4.5 18.6M9.7 11.7Q5 10.6 3 7.7",
  wave: "M2 15h4l3-9 4 13 3-9 2 4h4",
  stack: "m3 8 9-5 9 5-9 5-9-5zm0 5 9 5 9-5m-18 5 9 5 9-5",
  compare: "M4 20h17M7 16V9m5 7V4m5 12v-6",
  chevron: "m6 9 6 6 6-6",
  play: "m7 4 12 8-12 8z",
  pause: "M8 5v14m8-14v14",
  step: "m5 5 10 7-10 7zm14 0v14",
  arrow: "M5 12h14m-6-6 6 6-6 6",
  clock: "M12 3a9 9 0 1 0 .01 0M12 7v6l4 2",
  target: "M12 3a9 9 0 1 0 .01 0M12 8a4 4 0 1 0 .01 0",
  signal: "M3 19 8 9l4 5 6-10 3 5",
  repeat: "M20 7v5h-5m4-2a7 7 0 1 0 0 6",
  check: "M4 12l5 5L20 6",
  pulse: "M2 13h4l3-7 5 14 3-10 2 3h3",
  info: "M12 3a9 9 0 1 0 .01 0M12 11v6m0-10v1",
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  gauge: "M3 17a9 9 0 1 1 18 0M12 15l5-6m-5 6h.01",
} as const;
export function Icon({
  name,
  size = 18,
}: {
  name: keyof typeof paths;
  size?: number;
}) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name]} />
    </svg>
  );
}
