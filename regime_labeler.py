import numpy as np
import pandas as pd
from hmmlearn import hmm
from hmm_filter import forward_filter

def rolling_regime_probs(features: pd.DataFrame,
                         n_states: int = 2,
                         min_train: int = 504,
                         refit_every: int = 5,
                         random_state: int = 42) -> pd.DataFrame:

    """
    For each day t >= min_train, fit HMM on features[:t] (expanding window),
    then compute filtered probability for day t.
    
    Returns DataFrame with out-of-sample regime probabilities.
    """

    X = features.values
    T = len(X)
    K = n_states

    oos_probs = np.full((T,K), np.nan)

    state_vols = []

    for t in range(min_train, T):

        if (t-min_train) % refit_every == 0:

            train_X = X[:t]

            model = hmm.GaussianHMM(
                n_components=K,
                covariance_type="diag",
                n_iter=100,
                random_state=random_state,
                tol=1e-4
            )
            model.fit(train_X)

            # Reordering states by mean basket_vol
            vol_means = model.means_[:, 1]
            order = np.argsort(vol_means) # low volatility first

            # Reordering emission means, covars, transition matrix, startprob
            model.means_ = model.means_[order]
            model._covars_ = model._covars_[order].copy()
            # model.covars_ = model.covars_[order]
            model.transmat_ = model.transmat_[order][:, order]
            model.startprob_ = model.startprob_[order]

            # regime_labeler.py, inside the loop, right after the reordering block:
            if t + refit_every >= T:   # last refit block
                print("state means (last refit):\n", model.means_)
                print("state covars diag (last refit):\n", model.covars_)
                print("transition matrix (last refit):\n", model.transmat_)

            block_end = min(t + refit_every, T)
            block_probs = forward_filter(model, X[:block_end])

            oos_probs[t:block_end, :] = block_probs[t:block_end, :]

    return pd.DataFrame(
        oos_probs,
        index=features.index,
        columns=[f'p_state_{k}' for k in range(K)]
    )