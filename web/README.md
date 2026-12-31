# Who hangs up?

An interactive dashboard about the IBM Telco churn dataset, built with Next.js and TypeScript.

- **Results:** 703 dots, one per test customer, sort into each model's confusion matrix.
- **Compare:** the three models side by side, XGBoost's top features and the 14-network sweep.
- **Try it:** the trained XGBoost model runs in the browser on real or edited customers.
- **Data:** the churn imbalance, the 80/10/10 split and the engineered features.

Every number comes from the Python in this repo. `scripts/export_data.py` runs
`comparisons.py` unchanged and records what it passes to `visualize_data()`. The
14-network sweep is copied from the main README's chart. The README's results table and screenshots
use the same saved run as `data/results.json`, and a test checks that the table matches it.

## Run it

```bash
cd web
npm install
npm run dev      # http://localhost:3000
npm test         # includes a check against Python on all 703 test customers
npm run build    # static site in out/
```

## Refresh the data

The JSON files in `data/` are committed, so Python is only needed if you change a model.
From the repo root:

```bash
pip install -r requirements.txt
python web/scripts/export_data.py
```

If TensorFlow fails to import, install `numpy<2.4`.

The neural network has no fixed seed in `main.py`, so its score varies by run. The export trains it
11 times and keeps the run with the median F1 score, so the network's figures change a little each
time you refresh the data.

## How it fits together

| Path | What it does |
| :--- | :--- |
| `scripts/export_data.py` | Runs the comparisons and writes `data/*.json` |
| `core/model.ts` | Feature engineering and XGBoost inference in TypeScript |
| `core/results.ts` | Confusion counts and score histograms |
| `core/layout.ts` | Packs the dots into discs |
| `components/` | The view switcher and the charts in each view |

To deploy on Vercel, import the repo and set the root directory to `web`.
