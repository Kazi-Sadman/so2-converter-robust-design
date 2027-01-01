# Machine-learned rate models (Section 4.8, Table 4, SI S10 of the paper)

Copy the content of `study2` here into `study2` of the optimisation code (nothing is overwritten), then:

    pip install scikit-learn
    cd study2
    python ml_kinetics.py   # about 5 min, writes results/ml_kinetics.json
    python fit_metrics.py   # writes results/fit_metrics.json

| File | Content |
|---|---|
| ml_kinetics.py | gradient boosting, neural network, Gaussian process and hybrid model against the Hougen-Watson law |
| run_split.py | catalyst split of the benchmark converters, used by ml_kinetics.py |
| fit_metrics.py | RMSE, MAE and R2 of the rate laws |

The scripts use `study2/core.py`, `kinetics/` and `study2/results/ensembles.npz` of the optimisation code.
