// FD001 stores the 21 participant sensor channels in the order in Table 2 of
// Saxena, Goebel, Simon and Eklund, "Damage Propagation Modeling for Aircraft Engine Prognostics".
// https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf
const channels = [
  ["Fan inlet temp", "°R"],
  ["LPC outlet temp", "°R"],
  ["HPC outlet temp", "°R"],
  ["LPT outlet temp", "°R"],
  ["Fan inlet pressure", "psia"],
  ["Bypass pressure", "psia"],
  ["HPC total pressure", "psia"],
  ["Fan speed", "rpm"],
  ["Core speed", "rpm"],
  ["Engine pressure ratio", ""],
  ["HPC static pressure", "psia"],
  ["Fuel flow / Ps30", "pps/psi"],
  ["Corrected fan speed", "rpm"],
  ["Corrected core speed", "rpm"],
  ["Bypass ratio", ""],
  ["Burner fuel/air ratio", ""],
  ["Bleed enthalpy", ""],
  ["Fan speed demand", "rpm"],
  ["Corrected fan demand", ""],
  ["HPT coolant bleed", "lbm/s"],
  ["LPT coolant bleed", "lbm/s"],
] as const;

export function sensorLabel(id: number) {
  const channel = channels[id - 1];
  return channel ? `S${id} · ${channel[0]}` : `S${id}`;
}

export function sensorAxis(id: number) {
  const unit = channels[id - 1]?.[1];
  return unit ? `S${id} (${unit})` : `S${id}`;
}
