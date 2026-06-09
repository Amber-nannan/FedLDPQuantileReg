import numpy as np
from scipy.stats import norm, cauchy, laplace
import ray


def generate_error_term_data(dist_type: str, tau: float, n_samples: int, mu: float=0):
    """Generate a data stream from a specified distribution with location mu, and return the data along with the true quantiles."""
    if dist_type == 'normal':
        data = np.random.normal(mu, 1, n_samples)      # Normal(mu, 1)
        true_q = mu + norm.ppf(tau)
    elif dist_type == 'uniform':
        low, high = mu - 1, mu + 1
        data = np.random.uniform(low, high, n_samples) # Uniform(mu-1, mu+1)
        true_q = low + (high - low) * tau
    elif dist_type == 'cauchy':
        data = np.random.standard_cauchy(n_samples) + mu  # Cauchy(mu, 1)
        true_q = mu + cauchy.ppf(tau)
    elif dist_type == 'laplace':
        data = np.random.laplace(mu, 1, n_samples)       # Laplace(mu, 1)
        true_q = mu + laplace.ppf(tau)
    
    else:
        raise ValueError("Unsupported distribution type. Please choose 'normal', 'uniform', 'cauchy', or 'laplace'")
    
    return data.astype(np.float32), true_q.astype(np.float32)

def generate_data(dist_type: str, tau: float, n_samples: int, mu: float=0):
    """Generate synthetic data for quantile regression."""
    p = 6  # dimension of covariates
    
    # Generate data
    Sigma = np.array([[0.5 ** abs(j1 - j2) for j2 in range(p)] for j1 in range(p)])
    X_covariates = np.random.multivariate_normal(
        mean=np.zeros(p),
        cov=Sigma,
        size=n_samples
    ).astype(np.float32)  # shape: (n_samples, p)

    epsilon, true_q = generate_error_term_data(dist_type, tau, n_samples, mu)  # shape: (n_samples,)
    y = 1 + np.sum(X_covariates, axis=1) + epsilon
    data = np.hstack((X_covariates, y.reshape(-1, 1))).astype(np.float32)  # shape: (n_samples, p+1)

    true_beta = np.array([1 + true_q] + [1] * p)  # true coefficients including intercept
    return data, true_beta


def distribute_data(data, n_clients):
    """Randomly shuffle data and distribute proportionally to clients"""
    data = np.random.permutation(data)
    return np.split(data, n_clients)

def package_results(raw_results):
    """Standardized format for result packaging"""
    # estimate 是 最终估计的 beta_avg，长度为p
    # variance 是 最终beta对应的 variance，长度为p
    true_beta, estimates, variances  = zip(*raw_results)
    return {
        'estimates': np.array(estimates),
        'variances': np.array(variances),
        'true_beta': np.array(true_beta)
    }

def analyze_results(results, z_score=6.74735):
    """Analyze simulation results"""
    est = results['estimates']
    var = results['variances']
    true_beta = results['true_beta']
    
    # Calculate coverage probability
    lower = est - z_score * np.sqrt(var)
    upper = est + z_score * np.sqrt(var)
    coverage = np.mean((true_beta >= lower) & (true_beta <= upper))
    
    return {
        'coverage': coverage,
        'mse': np.mean((est-true_beta)**2)
    }

