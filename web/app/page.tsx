import Heatmap from "@/components/Heatmap";
import ModelComparison from "@/components/ModelComparison";
import Simulator from "@/components/Simulator";
import Story from "@/components/Story";
import Threshold from "@/components/Threshold";
import { churnRate, rows } from "@/core/customers";
import { int, pct, usd } from "@/core/format";
import { TREE_COUNT } from "@/core/model";

const REPO = "https://github.com/colinpmaloney/Telco-Customer-Churn";

export default function Page() {
  const all = churnRate(rows);
  const lostBills = rows.reduce((s, r) => s + (r.churned ? r.monthly : 0), 0);

  return (
    <>
      <header className="hero wrap">
        <nav>
          <span>Telco churn, explored</span>
          <a href={REPO}>Code on GitHub</a>
        </nav>
        <h1>Who hangs up?</h1>
        <p className="lede">
          A telecom company had {int(all.n)} customers. {int(all.churned)} of them left, taking{" "}
          {usd(lostBills)} a month in bills with them. Scroll to see who they were, then try to
          keep one.
        </p>
      </header>

      <main>
        <Story />

        <section className="wrap" aria-labelledby="map-title">
          <h2 id="map-title">A contract matters more than time</h2>
          <p className="intro">
            Loyalty builds slowly on a monthly plan. Even after five years, month-to-month customers
            leave more often than brand-new customers on a one-year contract.
          </p>
          <Heatmap />
        </section>

        <section className="wrap" aria-labelledby="sim-title">
          <h2 id="sim-title">Try to keep this customer</h2>
          <p className="intro">
            Build a customer and watch the risk move. This is the real XGBoost model, all{" "}
            {TREE_COUNT} trees of it, running in your browser.
          </p>
          <Simulator />
        </section>

        <section className="wrap" aria-labelledby="cut-title">
          <h2 id="cut-title">When is a customer worth a call?</h2>
          <p className="intro">
            A model gives you a risk score. Somebody still has to decide how high is high enough to
            act. Set the price of a retention offer and find the cutoff that earns the most on 703
            customers the model never saw in training.
          </p>
          <Threshold />
        </section>

        <section className="wrap" aria-labelledby="models-title">
          <h2 id="models-title">The cutoff mattered more than the model</h2>
          <ModelComparison />
        </section>
      </main>

      <footer className="wrap">
        <p>
          Data: IBM Telco Customer Churn, a public sample dataset about a fictional company. Eleven
          customers with no billing history were removed.
        </p>
        <p>
          Built with Next.js, TypeScript and hand-written SVG and canvas. Models trained in Python
          with NumPy, TensorFlow and XGBoost. <a href={REPO}>Read the code</a>.
        </p>
      </footer>
    </>
  );
}
