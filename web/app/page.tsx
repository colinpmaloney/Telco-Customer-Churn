import Groups from "@/components/Groups";
import Heatmap from "@/components/Heatmap";
import ModelComparison from "@/components/ModelComparison";
import Simulator from "@/components/Simulator";
import Threshold from "@/components/Threshold";
import Views, { type View } from "@/components/Views";
import { churnRate, rows } from "@/core/customers";
import { int, pct, usd } from "@/core/format";
import { TREE_COUNT } from "@/core/model";

const REPO = "https://github.com/colinpmaloney/Telco-Customer-Churn";

const all = churnRate(rows);
const lostBills = rows.reduce((s, r) => s + (r.churned ? r.monthly : 0), 0);
const totalBills = rows.reduce((s, r) => s + r.monthly, 0);

const STATS = [
  { label: "Customers", value: int(all.n) },
  { label: "Left", value: int(all.churned) },
  { label: "Churn rate", value: pct(all.rate, 1) },
  { label: "Monthly bills lost", value: usd(lostBills), detail: `${pct(lostBills / totalBills)} of all billing` },
];

const VIEWS: View[] = [
  {
    id: "overview",
    label: "Who left",
    content: (
      <>
        <dl className="stats">
          {STATS.map((s) => (
            <div key={s.label}>
              <dt>{s.label}</dt>
              <dd>{s.value}{s.detail && <span>{s.detail}</span>}</dd>
            </div>
          ))}
        </dl>
        <Groups />
        <div className="heading">
          <h2>A contract matters more than time</h2>
          <p>
            Even after five years, month-to-month customers leave more often than brand-new
            customers on a one-year contract.
          </p>
        </div>
        <Heatmap />
      </>
    ),
  },
  {
    id: "simulator",
    label: "Simulator",
    content: (
      <>
        <div className="heading">
          <h2>Try to keep this customer</h2>
          <p>
            Build a customer and watch the risk move. This is the real XGBoost model, all{" "}
            {TREE_COUNT} trees of it, running in your browser.
          </p>
        </div>
        <Simulator />
      </>
    ),
  },
  {
    id: "cutoff",
    label: "Cutoff",
    content: (
      <>
        <div className="heading">
          <h2>When is a customer worth a call?</h2>
          <p>
            Set the price of a retention offer and find the risk cutoff that earns the most, on 703
            customers the model never saw in training.
          </p>
        </div>
        <Threshold />
      </>
    ),
  },
  {
    id: "models",
    label: "Models",
    content: <ModelComparison />,
  },
];

export default function Page() {
  return (
    <>
      <Views title="Who hangs up?" views={VIEWS} action={<a href={REPO}>Code on GitHub</a>} />
      <footer className="wrap">
        <p>
          Data: IBM Telco Customer Churn, a public sample dataset about a fictional company. Eleven
          customers with no billing history were removed. Built with Next.js and TypeScript. Models
          trained in Python with NumPy, TensorFlow and XGBoost.
        </p>
      </footer>
    </>
  );
}
