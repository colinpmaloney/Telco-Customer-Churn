import Comparison from "@/components/Comparison";
import Dataset from "@/components/Dataset";
import Results from "@/components/Results";
import Simulator from "@/components/Simulator";
import Views, { type View } from "@/components/Views";
import { TREE_COUNT } from "@/core/model";

const REPO = "https://github.com/colinpmaloney/Telco-Customer-Churn";

/** From the README's feature engineering table and data_processing.py. */
const FEATURES = [
  ["Core products", "Internet plus phone subscriptions", "Measures service commitment"],
  ["Internet add-ons", "Security, support, protection and backup, counted", "More add-ons, more lock-in"],
  ["Unprotected", "No online security and no tech support", "Dissatisfied users are churn-prone"],
  ["Relationships", "Has a partner or dependents", "A stable home life goes with lower churn"],
  ["High risk", "$70 or more a month, 12 months or less, no two-year contract, both internet and phone", "Combines several warning signs"],
];

const VIEWS: View[] = [
  {
    id: "results",
    label: "Results",
    content: (
      <>
        <div className="heading">
          <h2>Three models, 703 test customers</h2>
          <p>Pick a model to see who it caught, who it missed and how sure it was.</p>
        </div>
        <Results />
      </>
    ),
  },
  { id: "compare", label: "Compare", content: <Comparison /> },
  {
    id: "try",
    label: "Try it",
    content: (
      <>
        <div className="heading">
          <h2>Ask the model about a customer</h2>
          <p>
            The trained XGBoost model, all {TREE_COUNT} trees of it, runs in your browser. Step
            through real test customers, or change one and see the score move.
          </p>
        </div>
        <Simulator />
      </>
    ),
  },
  {
    id: "data",
    label: "Data",
    content: (
      <>
        <Dataset />
        <div className="heading">
          <h2>Five features added by hand</h2>
          <p>Derived from the original columns before training.</p>
        </div>
        <div className="panel">
          <dl className="features">
            {FEATURES.map(([name, definition, why]) => (
              <div key={name}><dt>{name}</dt><dd>{definition}</dd><dd className="note">{why}</dd></div>
            ))}
          </dl>
        </div>
      </>
    ),
  },
];

export default function Page() {
  return (
    <>
      <Views title="Who hangs up?" views={VIEWS} action={<a href={REPO}>Code on GitHub</a>} />
      <footer className="wrap">
        <p>
          Predicting customer churn with logistic regression written in NumPy, a TensorFlow neural
          network and XGBoost. Data: IBM Telco Customer Churn, a public sample dataset.
        </p>
        <p>Built by <a href="https://resume-site-peach-eight.vercel.app">Colin Maloney</a></p>
      </footer>
    </>
  );
}
