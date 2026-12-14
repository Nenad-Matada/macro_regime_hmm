"""
Forward filtering for Gaussian HMM.
Produces casual regime probabilities: P(state_t | x_{1:t}).
"""
import numpy as np
from scipy.stats import multivariate_normal

def forward_filter(model, X: np.ndarray) -> np.ndarray:
    """
    Compute filtered state probabilities using the forward algorithm.
    
    Parameters
    ----------
    model : fitted hmmlearn GaussianHMM
    X : (T, D) array of features
    
    Returns
    -------
    filtered_probs : (T, K) array where row t = P(state_t | x_{1:t})
    """

    T,D = X.shape
    K = model.n_components

    emission_probs = np.zeros((T,K))

    for k in range(K):
        emission_probs[:,k] = multivariate_normal.pdf(
            X,
            mean= model.means_[k],
            cov=model.covars_[k]
        )

    # forward recursion
    filtered_probs = np.zeros((T,K))

    alpha = model.startprob_ * emission_probs[0, :]
    alpha = alpha / alpha.sum() # normalize
    filtered_probs[0, :] = alpha

    for t in range(1,T):
        alpha = (model.transmat_.T @ alpha) * emission_probs[t, :]
        alpha = alpha / alpha.sum()

        filtered_probs[t, :] = alpha

    return filtered_probs