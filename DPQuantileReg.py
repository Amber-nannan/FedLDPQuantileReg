import numpy as np
from typing import Optional

class DPQuantileReg:
    """Base class for differential privacy quantile regression"""
        
    def __init__(self, tau=0.5, r=0.5, true_beta=None,
     track_history=False, burn_in_ratio=0, use_true_beta_init=False,a=0.51,b=100,c=2,
                seed=2025):
        self.tau = tau
        self.r = r
        self.true_beta = true_beta
        self.track_history = track_history
        self.burn_in_ratio = burn_in_ratio
        self.use_true_beta_init = use_true_beta_init 
        self.beta_avg_history = {}
        self.variance_history = {}
        self.a = a
        self.b = b
        self.c0 = c
        self.seed=seed

    def _lr_schedule(self,step,c0=2,a=0.51,b=100):
        """
        Learning rate schedule
        """
        lr = c0 / (step**a + b)
        return lr

    def reset(self, beta_est: Optional[np.ndarray]=None):
        """Reset training state"""
        if self.use_true_beta_init and self.true_beta is not None:
            self.beta_est = self.true_beta.copy()  # Start from true value
        elif beta_est is not None:
            self.beta_est = beta_est.copy()
        else:
            np.random.seed(self.seed)
            self.beta_est = np.random.normal(0, 1, size=len(self.true_beta))
            
        self.beta_avg = np.zeros_like(self.beta_est)
        self.n = 0
        self.step = 0
        
        # Online inference statistics 
        self.v_a = np.zeros_like(self.beta_est)
        self.v_b = np.zeros_like(self.beta_est)
        self.v_q = np.zeros_like(self.beta_est)
        self.v_s = 0.0 
        self.errors = []   # mse

    def _compute_gradient(self, x: np.ndarray, y: float) -> np.ndarray:
        """Core gradient computation"""
        if x.shape[0] + 1 == self.beta_est.shape[0]:
            x = np.hstack((1.0, x))    # Add intercept term if missing
        resid = y - float(np.dot(x, self.beta_est))
        # if np.random.rand() < self.r:
        #     s = int(resid < 0) 
        # else:
        #     s = np.random.binomial(1, 0.5)

        # if s == 0:
        #     coef = (1 - self.r + 2 * self.tau * self.r) / (2.0 * self.r)
        # else:
        #     coef = -(1 + self.r - 2 * self.tau * self.r) / (2.0 * self.r)
        # delta = coef * x    # shape: (p,)

        ###################### 这是DP-SGD（对照组）######################
        # DP-SGD baseline: add Laplace noise to gradient
        scale = 1 / np.log((1 + self.r) / (1 - self.r))
        noise = np.random.laplace(0, scale, size=len(self.beta_est))
        if resid > 0:
            coef = self.tau
        elif resid < 0:
            coef = self.tau - 1
        else:
            coef = 0
        delta = coef * x + noise
        ###################### 这是DP-SGD（对照组）######################
        return delta

    def _update_estimator(self, delta: np.ndarray, lr: float):
        """Vector update for beta."""
        self.beta_est = self.beta_est + lr * delta
        self.step += 1

    def _update_stats(self):
        """Update running average and (simple) variance proxy."""
        self.n += 1
        prev_weight = (self.n - 1) / self.n
        self.beta_avg = prev_weight * self.beta_avg + self.beta_est / self.n

        # Update variance statistics
        term = self.n**2
        self.v_a += term * (self.beta_avg ** 2)   # 下面三个都是长度 p 的向量   
        self.v_b += term * self.beta_avg
        self.v_q += term * np.ones_like(self.v_q)
        self.v_s += 1   # 标量，因为对所有坐标一样

        if self.track_history and (self.true_beta is not None):
            self.errors.append(np.mean((self.beta_avg - self.true_beta)**2))  # mse
            # Record beta_avg and variance for the current sample size
            self.beta_avg_history[self.n] = self.beta_avg.copy()
            self.variance_history[self.n] = self.get_variance()  # variance[j] 对应于 β_j 的自归一化方差估计
            

    def fit(self, data_stream):
        """Single-machine training method"""
        self.reset()
        n_samples = len(data_stream)
        burn_in = int(n_samples * self.burn_in_ratio)  # Calculate burn-in sample size
        for idx, data in enumerate(data_stream):
            # Calculate learning rate for the current step
            lr = self._lr_schedule(self.step + 1,
                            c0=self.c0,a=self.a,b=self.b)
            
            # Compute gradient and update estimator
            x, y = data[:-1], data[-1]
            delta = self._compute_gradient(x, y)
            self._update_estimator(delta, lr)
            
            # Skip statistics update during burn-in phase
            if idx >= burn_in:
                self._update_stats()
            
            # Early stopping check
            if self.step >= n_samples:
                break

    def fit_batch(self,data,batch_sizes):
        """Batch training method"""
        self.reset()
        idx = 0
        total_samples = data.shape[0]
        for m_round, bs in enumerate(batch_sizes, start=1):
            if idx >= total_samples:
                break

            lr_round = self._lr_schedule(m_round, c0=self.c0, a=self.a, b=self.b)

            grad_sum = np.zeros_like(self.beta_est)
            cnt = 0
            while cnt < bs and idx < total_samples:
                sample = data[idx]
                x, y = sample[:-1], sample[-1]
                grad_sum += self._compute_gradient(x, y)
                idx += 1
                cnt += 1

            if cnt == 0:
                break

            grad_avg = grad_sum / cnt
            self._update_estimator(grad_avg, lr_round)
            self._update_stats()  # batch_fit 中时按照轮次 update_stats （方差可能不太可用）


    def get_stats_history(self):
        """Get the history of beta_avg and variance statistics"""
        if not self.track_history:
            return None
        stats = {
            "beta_avg": self.beta_avg_history,
            "variance": self.variance_history
        }
        return stats

    def get_variance(self):
        """Get variance estimation"""
        if self.n == 0:
            return np.zeros_like(self.beta_avg)
        return (self.v_a - 2 * self.beta_avg * self.v_b
                     + (self.beta_avg ** 2) * self.v_q) / (self.n**2 * self.v_s)
