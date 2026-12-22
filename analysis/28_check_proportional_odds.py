"""Check of the proportional-odds code of this study (common.POFit) against statsmodels on simulated data.

The same simulated data as the unit test proportional_odds_matches_statsmodels in tests_sanity.py (600 observations, three
covariates, five ordered categories). The supplement quotes the result in the software row of Supplementary Table 3.

Usage: python -P -X utf8 analysis/28_check_proportional_odds.py
Output: tables/ms_proportional_odds_check.csv (no patient data are read)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.miscmodels.ordinal_model import OrderedModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import POFit  # noqa: E402

TAB = HERE.parent / "tables"


def main():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 3))
    y = np.digitize(X @ [0.8, -0.5, 0.0] + rng.logistic(size=600), [-1.5, -0.3, 0.6, 1.8])
    ours = POFit(y, X)
    ref = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False)
    assert ours.converged
    diff = float(np.max(np.abs(np.asarray(ours.beta) - np.asarray(ref.params[:3]))))
    out = pd.DataFrame([{"n": len(y), "covariates": X.shape[1], "categories": int(len(np.unique(y))),
                         "max_abs_difference_of_coefficients": diff, "statsmodels": statsmodels.__version__}])
    out.to_csv(TAB / "ms_proportional_odds_check.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
