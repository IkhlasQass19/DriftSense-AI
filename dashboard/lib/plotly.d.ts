declare module "plotly.js-basic-dist-min" {
  type Plot = {
    react: (
      div: HTMLElement,
      data: object[],
      layout: object,
      config: object,
    ) => Promise<HTMLElement>;
    purge: (div: HTMLElement) => void;
    Plots: { resize: (div: HTMLElement) => Promise<void> };
  };
  const Plotly: Plot;
  export default Plotly;
}
