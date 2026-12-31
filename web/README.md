# Who hangs up?

An interactive dashboard about the IBM Telco churn dataset, built with Next.js and TypeScript.

- **Who left:** 7,032 canvas dots, one per customer, regroup when you pick a grouping.
- **Heatmap:** churn by contract and tenure, filtered by internet service.
- **Simulator:** the trained XGBoost model runs in the browser and scores a customer you build.
- **Cutoff explorer:** turns model scores into dollars, so you can see which cutoff pays.
- **Model comparison:** all three models from this repo, with tuned cutoffs and 95% ranges.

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

The script reuses the repo's own data processing and model code. It differs from `main.py` in one
way: the neural network's early stopping watches the validation set instead of the test set, so the
test scores stay honest. Its numbers can shift slightly between machines.

## How it fits together

| Path | What it does |
| :--- | :--- |
| `scripts/export_data.py` | Trains the models and writes `data/*.json` |
| `core/model.ts` | Feature engineering and XGBoost inference in TypeScript |
| `core/evaluation.ts` | Confusion counts and net value at each cutoff |
| `core/layout.ts` | Packs the dots into discs |
| `components/` | The view switcher and the charts in each view |

To deploy on Vercel, import the repo and set the root directory to `web`.
