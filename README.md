# DriveLens | Motor Insurance Risk Pricing

**[Try the live dashboard](https://sandhu14078.github.io/DriveLens/)** in your browser. No download or sign-in required.

For one policy in the test set, the model estimated **€191.68** in annual losses. The insurer paid **€9,742**. DriveLens lets you change the driver profile, see why the estimate moves and check how well it holds up across thousands of policies.

Select **Guided demo** to follow that policy. To use DriveLens offline, [download the ZIP](https://github.com/Sandhu14078/DriveLens/archive/refs/heads/main.zip), extract it and open `index.html`.

![Driver inputs and a live estimate showing annual loss, monthly average and payout probability](docs/estimator.png)

## What you can try

- Change the driver's bonus–malus score from 62 to 100. In the demo, the annual estimate rises from €191.68 to €925.61. The recorded payout disappears once the profile changes.
- Switch to six months of cover. The expected cost for the term halves while the annual rate stays the same.
- Save up to three scenarios side by side, or open **Model lab** to compare predictions and inspect the errors by risk group.

## How it works

The [freMTPL2 data](data/README.md) contains 678,013 French motor policies and 26,639 payment records. The Python pipeline checks the Kaggle CSVs against OpenML, joins 26,444 payments to policies and records the 195 unmatched payments separately.

The main model multiplies **payments per year** (Poisson regression) by **average cost per payment** (Gamma regression). It then applies a calibration factor learned from the training set. Reported claims are counted separately because some never lead to a payment.

The other models include a portfolio average, linear regression, direct Tweedie regression and two XGBoost frequency models paired with Gamma severity. The pipeline reserves 20% of policies for testing and uses three-fold cross-validation on the training set to choose tree depth and count.

## What the test set showed

Across 135,603 held-out policies, the observed loss was **€165.70 per insured year**. The tuned model had the lowest Tweedie deviance of the six models. In the highest risk group, it overestimated losses by **€242.51 per insured year**.

| Model | Estimated loss per year | Tweedie deviance ↓ | Gini ↑ |
| --- | ---: | ---: | ---: |
| Portfolio average | €167.46 | 86.481 | 0.000 |
| Poisson × Gamma | €167.97 | 84.079 | 0.286 |
| Tuned XGBoost × Gamma | €168.02 | 83.557 | 0.288 |

![Predicted and observed losses for the tuned model across ten risk groups](docs/calibration.png)

A close portfolio average can hide large errors for a group or a single driver. DriveLens estimates historical claim costs in France and excludes expenses, taxes and profit. It cannot issue insurance quotes.

## Run the analysis

The dashboard uses HTML, CSS and plain JavaScript. The training pipeline uses Python 3.12, pandas, NumPy, SciPy, scikit-learn, XGBoost and Matplotlib.

From the project root in PowerShell, run the following to download the data, train the models and score [one example policy](examples/policy.csv).

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m drivelens
& $py -m drivelens.predict examples/policy.csv --tuned
& $py -m unittest discover -s tests
```

The example returns **€104.73** with Poisson × Gamma and **€118.02** with tuned XGBoost × Gamma. The first run needs internet access. Later runs reuse the verified files. Look in `outputs/lab/` for the cleaning audit, validation plots, predictions and scores. Run `& $py -m drivelens.export` to refresh the dashboard models after retraining.

For the browser checks, install Node.js and Chrome, then run `npm install --no-save --no-package-lock playwright-core@1.66.0` and `node tests/browser.cjs`. Add `--app-only` to test the interface without training Python models. With R installed, `Rscript tests/crosscheck.R` independently checks the fitted distributions after training.

## Future improvements

- Test on a newer portfolio with policy dates to measure how estimates change over time.
- Compare calibration methods for the highest risk groups using only training folds.

## Credits

I maintain this public edition as [@Sandhu14078](https://github.com/Sandhu14078). It grew out of a probability and statistics project by Muhammad Ahad Ali, Muhammad Hikman, Ibrahim and Zohaib Hassan Khan. Gemini suggested the initial idea. Codex assisted with implementation, testing and documentation.
