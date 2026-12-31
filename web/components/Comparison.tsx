import { IMPORTANCE } from "@/core/model";
import { models, sweep, type Model } from "@/core/results";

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
  const nn = models.find((m) => m.id === "nn")!;
  const seconds = (m: Model) => parseFloat(m.metrics.Latency!);
  const fastest = models.reduce((a, b) => (seconds(b) < seconds(a) ? b : a));
  return (
    <>
      <div className="heading">
        <h2>{winner.name} has the best F1 score of the three</h2>
        <p>All three models scored on the same 703 test customers.
          {fastest.name === winner.name && " It is also the fastest to train."} The best of the 14
          networks below reaches {f1(sweep[0].f1)}.
        </p>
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
                  <td>{m.metrics.Latency}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">
          Thresholds are fixed at 0.57 for logistic regression and the neural network. XGBoost&apos;s
          is swept on the validation set. Figures marked (val) are from the validation set. Training
          times were all measured in the same run and depend on the machine.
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
            <p className="note">F1 score by layer sizes and dropout. The main comparison uses {sweep.find((s) => s.id === nn.metrics.Model)!.name}.</p>
          </div>
          <Bars items={sweep.map((s) => ({ name: s.name, value: s.f1 }))} format={f1} />
        </div>
      </div>
    </>
  );
}
