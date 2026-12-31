export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
export const int = (v: number) => Math.round(v).toLocaleString("en-US");
export const usd = (v: number) => `${v < 0 ? "−" : ""}$${int(Math.abs(v))}`;
