import { f1Gap, models } from "@/core/evaluation";

const LO = 0.5, HI = 0.75;
const at = (v: number) => `${((v - LO) / (HI - LO)) * 100}%`;

export default function ModelComparison() {
  const [lr, , xgb] = models;
  return (
    <>
      <div className="heading">
        <h2>The cutoff mattered more than the model</h2>
        <p>
        Logistic regression scored {lr.f1Fixed.toFixed(2)} with a cutoff picked by hand. Tuning that
        one number on validation data lifted it to {lr.f1.toFixed(2)}, with no retraining. The
        neural network was already near its best and slipped slightly. XGBoost still leads at{" "}
        {xgb.f1.toFixed(2)}, but the ranges overlap.
        </p>
      </div>
      <div className="panel">
        <div className="legend">
          <span><i className="hollow" />Untuned cutoff</span>
          <span><i style={{ background: "var(--accent)" }} />Tuned cutoff, with 95% range</span>
        </div>
        <div className="ranges">
          {models.map((m) => (
            <div key={m.id} className="range">
              <span>{m.name}</span>
              <div
                className="track" role="img"
                aria-label={`F1 ${m.f1Fixed.toFixed(3)} untuned, ${m.f1.toFixed(3)} tuned, 95% range ${m.f1Low.toFixed(3)} to ${m.f1High.toFixed(3)}`}
              >
                <i className="span" style={{ left: at(m.f1Low), right: `calc(100% - ${at(m.f1High)})` }} />
                <i className="dot hollow" style={{ left: at(m.f1Fixed) }} />
                <i className="dot" style={{ left: at(m.f1) }} />
              </div>
            </div>
          ))}
          <div className="range ticks" aria-hidden="true">
            <span>F1 score</span>
            <div className="track">{[0.5, 0.55, 0.6, 0.65, 0.7, 0.75].map((t) => <em key={t} style={{ left: at(t) }}>{t.toFixed(2)}</em>)}</div>
          </div>
        </div>
        <div className="scroll">
          <table className="data">
            <thead><tr><th scope="col">Model</th><th scope="col">F1, untuned</th><th scope="col">F1, tuned</th><th scope="col">Tuned cutoff</th><th scope="col">ROC AUC</th><th scope="col">Accuracy</th></tr></thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.id}><th scope="row">{m.name}</th><td>{m.f1Fixed.toFixed(3)}</td><td>{m.f1.toFixed(3)}</td><td>{m.threshold.toFixed(2)}</td><td>{m.auc.toFixed(3)}</td><td>{m.accuracy.toFixed(3)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">
          Scored on 703 held-out customers, 199 of whom left. Untuned cutoffs are 0.57 for logistic
          regression and the neural network, and 0.50 for XGBoost. Tuned cutoffs were chosen on
          separate validation data. The 95% interval for XGBoost&apos;s lead over logistic regression
          runs from {f1Gap[0].toFixed(3).replace("-", "−")} to {f1Gap[1].toFixed(3)}, from 1,000 bootstrap resamples.
        </p>
      </div>
    </>
  );
}
