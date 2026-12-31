import { IMPORTANCE } from "@/core/model";
import { README_TIMES, SWEEP, models } from "@/core/results";

const LABELS: Record<string, string> = {
  IsHighRisk: "High risk flag (engineered)",
  "Contract_Two year": "Two-year contract",
  "Contract_One year": "One-year contract",
  "InternetService_Fiber optic": "Fiber internet",
  "PaymentMethod_Electronic check": "Pays by electronic check",
  tenure: "Months with the company",
};
const label = (f: string) =>
  LABELS[f] ?? (f.endsWith("_No internet service") ? `No internet (${f.split("_")[0]} column)` : f);

function Bars({ items, format }: { items: { name: string; value: number }[]; format: (v: number) => string }) {
  const max = Math.max(...items.map((i) => i.value));
  return (
    <ul className="bars">
      {items.map((i) => (
        <li key={i.name}>
          <span>{i.name}</span>
          <div><i style={{ width: `${(i.value / max) * 100}%` }} /></div>
          <b>{format(i.value)}</b>
        </li>
      ))}
    </ul>
  );
}

const f1 = (v: number) => v.toFixed(3);

export default function Comparison() {
  const scores = models.map((m) => ({ name: m.name, value: Number(m.metrics["F1-Score"]) }));
  const winner = scores.reduce((a, b) => (b.value > a.value ? b : a));
  return (
    <>
      <div className="heading">
        <h2>{winner.name} has the best F1 score</h2>
        <p>All three models scored on the same 703 test customers. It is also the fastest to train.</p>
      </div>
      <div className="panel">
        <Bars items={scores} format={f1} />
        <div className="scroll">
          <table className="data">
            <thead><tr><th scope="col">Model</th><th scope="col">F1 score</th><th scope="col">Accuracy</th><th scope="col">Cost (J)</th><th scope="col">Threshold</th><th scope="col">Training time</th></tr></thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.id}>
                  <th scope="row">{m.name}</th>
                  <td>{m.metrics["F1-Score"]}</td>
                  <td>{m.metrics.Accuracy ?? (m.metrics["Val Accuracy"] ? `${m.metrics["Val Accuracy"]} (val)` : "–")}</td>
                  <td>{m.metrics["Cost (J)"] ?? (m.metrics["Val Cost (J)"] ? `${m.metrics["Val Cost (J)"]} (val)` : "–")}</td>
                  <td>{m.threshold.toFixed(2)}</td>
                  <td>{README_TIMES[m.id]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">
          Thresholds are fixed at 0.57 for logistic regression and the neural network. XGBoost&apos;s
          is swept on the validation set. The neural network&apos;s early stopping watched the test
          customers, and its scores here are the median run of 11. Training times are the medians
          recorded in the project README, whose network scores come from a separate set of runs.
        </p>
      </div>

      <div className="two">
        <div className="panel">
          <div>
            <h3>What XGBoost relies on</h3>
            <p className="note">Top features by gain, the average improvement per split</p>
          </div>
          <Bars items={IMPORTANCE.map((i) => ({ name: label(i.feature), value: i.gain }))} format={(v) => v.toFixed(1)} />
        </div>
        <div className="panel">
          <div>
            <h3>14 neural networks compared</h3>
            <p className="note">F1 score by layer sizes and dropout, median of 12 sweeps. The gaps are smaller than the run-to-run variation, so there is no clear winner.</p>
          </div>
          <Bars items={SWEEP.map((s) => ({ name: s.name, value: s.f1 }))} format={f1} />
        </div>
      </div>
    </>
  );
}
