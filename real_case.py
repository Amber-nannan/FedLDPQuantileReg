from util_fdp import *
import sys
sys.path.append('..')
from util import *
from FedDPQuantileReg import FedDPQuantileReg
from DPQuantileReg import DPQuantileReg
import pickle
import os
from scipy.stats import norm
from scipy.optimize import root
from scipy.optimize import minimize
import numpy as np
import pandas as pd

import numpy as np
from scipy.optimize import minimize

def solve_global_beta(data, taus, beta0=None, add_intercept=True):
    """
    使用由 scipy.optimize.minimize 直接最小化 Check Loss 的方法求解分位数回归。
    比求根法更稳定，且去除了 Python 循环以提升速度。
    """
    
    # 1. 数据预处理与向量化 (Vectorization)
    # 将分散的 list 数据块合并为一个大的矩阵，利用 numpy 的并行计算能力
    X_list = []
    y_list = []
    tau_vec_list = [] # 用于构建每个样本对应的 tau 值
    
    for i, data_k in enumerate(data):
        X_k = data_k[:, :-1]
        y_k = data_k[:, -1]
        current_tau = taus[i]
        tau_vec_k = np.full(y_k.shape[0], current_tau)

        X_list.append(X_k)
        y_list.append(y_k)
        tau_vec_list.append(tau_vec_k)
    X_full = np.vstack(X_list)
    y_full = np.concatenate(y_list)
    tau_full = np.concatenate(tau_vec_list)

    if add_intercept:
        X_full = np.hstack([np.ones((X_full.shape[0], 1)), X_full])   
    n, p = X_full.shape
    if beta0 is None:
        # 使用最小二乘法 (OLS) 的解作为初始猜测，这通常比全0更接近最优解，能加速收敛
        try:
            beta0 = np.linalg.lstsq(X_full, y_full, rcond=None)[0]
        except:
            beta0 = np.zeros(p)
            
    # 2. 定义目标函数：Check Loss (Pinball Loss)
    def quantile_loss(beta):
        resid = y_full - X_full @ beta        
        loss_vectors = resid * (tau_full - (resid < 0).astype(float))
        return np.sum(loss_vectors)

    # 3. 求解
    # 使用 'SLSQP' 或 'L-BFGS-B'。对于分位数回归，SLSQP 通常表现良好。
    # 如果数据极其病态，可以使用 method='Powell' (无导数方法，极其稳定但稍慢)
    res = minimize(quantile_loss, beta0, method='SLSQP', tol=1e-5)
    
    if not res.success:
        # 如果 SLSQP 失败，尝试 Powell 方法作为 fallback，它极其稳健
        res = minimize(quantile_loss, beta0, method='Powell', tol=1e-4)
        if not res.success:
             raise RuntimeError(f"Optimization failed: {res.message}")     
    return res.x

def save_pickle(var, file_path):
    """Save variables to pickle file"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(var, f)

def load_pickle(file_path):
    """Load variables from pickle file"""
    with open(file_path, 'rb') as f:
        return pickle.load(f)

def get_Em_list(n_samples,E_mode='C5',warmup_ratio=0.05):
    if E_mode == 'C1':
        Em_list = [1] * n_samples
    elif E_mode == 'C5':
        warmup = int(n_samples * warmup_ratio)
        Em_list = [1] * warmup + [5] * ((n_samples-warmup)//5)
    elif E_mode == 'log':
        warmup = int(n_samples * warmup_ratio)
        Em_list = [1] * warmup
        remaining = n_samples-warmup
        cur,n = 0,2     # Start from log₂(2)
        while cur + math.ceil(math.log2(n)) < remaining:
            step = math.ceil(math.log2(n))
            Em_list.append(step); cur += step; n += 1
        if cur < remaining:
            Em_list.append(remaining - cur)
    else:
        raise ValueError('E_mode must be C1, C5 or log')
    return Em_list


def train(clients_data, Em_list, taus, client_rs, n_clients, pk,
          a=0.51, b=100,c=2, return_history=False):
    import time

    time1 = time.time()
    global_true_beta = solve_global_beta(clients_data, taus)
    time2 = time.time()
    print('solve_global_beta time: ', time2 - time1)
    model = FedDPQuantileReg(n_clients=n_clients, client_rs=client_rs,taus=taus,
                            true_beta=global_true_beta, pk=pk,
                            a=a, b=b,c=c,track_history=return_history)
    model.fit(clients_data, Em_list)
    time3 = time.time()
    print('fit time: ', time3 - time2)

    if return_history:
        return global_true_beta, model.get_stats_history()
    else:
        return global_true_beta, model.beta_avg, model.get_variance()

if __name__ == '__main__':
    client_train = load_pickle('/mnt/fed-ldp-quantile-reg/train_data.pkl')
    n_clients = len(client_train)
    tauss = [
        [0.3] * n_clients,
        [0.5] * n_clients,
        [0.8] * n_clients,
        [0.9] * n_clients,
    ]
    client_rss = [
        [0.25] * n_clients,
        np.linspace(0.25, 0.9, n_clients).tolist(),
        [0.9] * n_clients
    ]
    E_modes_mapping = {
        'C1': get_Em_list(n_samples=13276, E_mode='C1'),
        'C5': get_Em_list(n_samples=13276, E_mode='C5'),
        'log': get_Em_list(n_samples=13276, E_mode='log')
    }

    a=0.51; b=100; c=20
    n_list = []
    for data_k in client_train:
        n = data_k.shape[0]
        n_list.append(n)
    N = sum(n_list)
    pk = [n / N for n in n_list]

    Em_list = get_Em_list(n_samples=13276, E_mode='log', warmup_ratio=0.05)

    result = {}
    for taus in tauss:
        result[taus[0]] = {}
        for i,client_rs in enumerate(client_rss):
            rs_name = 'hetero' if i == 1 else str(client_rs[0])
            result[taus[0]][rs_name] = {}
            for E_mode in E_modes_mapping:
                result[taus[0]][rs_name][E_mode] = train(
                    clients_data=client_train, Em_list=E_modes_mapping[E_mode],
                    taus=taus, client_rs=client_rs, n_clients=n_clients, pk=pk,
                    a=a, b=b, c=c, return_history=False)

    save_pickle(result, '/mnt/fed-ldp-quantile-reg/real_case_model.pkl')
    print('done!')
