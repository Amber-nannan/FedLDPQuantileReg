import sys
import time
sys.path.append('..')
from util import *
from FedDPQuantileReg import FedDPQuantileReg
from DPQuantileReg import DPQuantileReg
import pickle
import os
from scipy.stats import norm
from scipy.optimize import root
import math

def objective(beta, Xs, ys, taus,smooth=10.0):
    """Smoothed first-order condition for quantile regression."""
    p = beta.shape[0]
    K = len(Xs)
    agg = np.zeros(p)
    for X_k, y_k, tau_k in zip(Xs, ys, taus):
        resid = y_k - X_k.dot(beta)           # shape (n_k,)
        z = np.clip(smooth * resid, -50, 50)
        indicator = 1.0 / (1.0 + np.exp(z))   # shape (n_k,)
        scores = (tau_k - indicator)[:, None] * X_k  # (n_k, p)
        agg += scores.mean(axis=0)  # average over observations of client k
    agg = agg / K  # average over clients
    return agg

def solve_global_beta(data, taus, beta0=None, add_intercept=True):
    # split Xs, ys
    Xs = [data_k[:, :-1] for data_k in data]
    ys = [data_k[:, -1] for data_k in data]
    if add_intercept:
        Xs = [np.hstack([np.ones((X_k.shape[0], 1)), X_k]) for X_k in Xs]
    K = len(Xs)
    p = Xs[0].shape[1]
    if beta0 is None:
        beta0 = np.zeros(p)
    sol = root(lambda b: objective(b, Xs, ys, taus), beta0, method='hybr')
    if not sol.success:
        raise RuntimeError("root finding failed: " + sol.message)
    return sol.x

def _gen_power_seq(alpha, max_len):
    """Generate [⌈1^α⌉, ⌈2^α⌉, …, ⌈max_len^α⌉]"""
    return [int(math.ceil((i+1)**alpha)) for i in range(max_len)]

def get_Em_list(T, warm_up=0.05, typ='log', E_cons=1, T_mode='rounds'):
    """
    Generate the list of local iteration counts
    
    Returns:
        Total sample size, iteration counts list
    """
    if T_mode == 'rounds':    # Based on communication rounds
        pre = int(T * warm_up)
        minor = T - pre
        if typ == 'log':
            Em_minor = [int(np.ceil(np.log2(m+1))) for m in range(1, minor+1)]
        elif typ == 'cons':
            Em_minor = [E_cons] * minor
        elif isinstance(typ, (int, float)) and typ > 0:
            # Power growth
            Em_minor = _gen_power_seq(typ, minor)
        else:
            raise ValueError("typ must be 'log', 'cons', or a float in (0,1].")
        return pre + sum(Em_minor), [1] * pre + Em_minor
    
    elif T_mode == 'samples':     # Based on total sample size
        total_samples   = T
        warm_up_samples = int(total_samples * warm_up)
        remaining       = total_samples - warm_up_samples

        if typ == 'cons':
            rounds, leftover = divmod(remaining, E_cons)
            Em_list = [1]*warm_up_samples + [E_cons]*rounds
            if leftover > 0:
                Em_list.append(leftover)
            return total_samples, Em_list
            
        elif typ == 'log':
            Em, cur, n = [], 0, 2         # Start from log₂(2)
            while cur + math.ceil(math.log2(n)) < remaining:
                step = math.ceil(math.log2(n))
                Em.append(step); cur += step; n += 1
            if cur < remaining:
                Em.append(remaining - cur)
            return total_samples, [1]*warm_up_samples + Em

        elif isinstance(typ, (int, float)) and typ > 0:
            Em, cur, n = [], 0, 1
            while cur + math.ceil(n**typ) < remaining:
                step = math.ceil(n**typ)
                Em.append(step); cur += step; n += 1
            if cur < remaining:
                Em.append(remaining - cur)
            return total_samples, [1]*warm_up_samples + Em
        else:
            raise ValueError("typ must be 'log', 'cons', or a float in (0,1].")
    else:
        raise ValueError("T_mode must be 'rounds' or 'samples'.")

def save_pickle(var, file_path):
    """Save variables to pickle file"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(var, f)

def load_pickle(file_path):
    """Load variables from pickle file"""
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def train(seed, dist_type, taus, client_rs, n_clients, T, E_typ='log', E_cons=1,
          gene_process='homo', mode='federated', use_true_beta_init=False, a=0.51, b=100,c=2,
          return_history=False,T_mode='rounds'):
    """
    Single federated experiment
    
    Params:
        mode: 'federated' (federated training) or 'global' (global training)
        T_mode: 'rounds' (based on communication rounds) or 'samples' (based on total sample size)
    """
    taus = [taus] * n_clients if isinstance(taus, (int, float)) else taus
    np.random.seed(42)
    # mus = np.random.randn(n_clients) if gene_process == 'hete' else np.zeros(n_clients)
    if gene_process == 'hete':
        mus = np.random.randn(n_clients)
    elif gene_process == 'homo' or gene_process=='hete_d':
        mus = np.zeros(n_clients)
    elif isinstance(gene_process,float):
        mus = np.random.normal(loc=0,scale=gene_process,size=n_clients)
        
    clients_data = []
    ET, Em_list = get_Em_list(T, typ=E_typ, E_cons=E_cons, T_mode=T_mode)

    if gene_process != 'hete_d':
        for k in range(n_clients):
            data, _ = generate_data(dist_type, taus[k], ET, mu=mus[k])    # ET samples
            clients_data.append(data)
        global_true_beta = solve_global_beta(clients_data, taus)

    elif gene_process == 'hete_d':
        # Three distribution types: normal, uniform, cauchy
        distribution_pool = ['normal', 'uniform', 'cauchy']
        
        # Divide n_clients among three distributions as evenly as possible
        c1 = n_clients // 3
        c3 = n_clients - 2*c1
        # Get dist_list, e.g., for 10 machines => ['normal','normal','normal', ... 'uniform' x3, 'cauchy' x4]
        dist_list = []
        dist_list += [distribution_pool[0]] * c1
        dist_list += [distribution_pool[1]] * c1
        dist_list += [distribution_pool[2]] * c3
        
        # Generate corresponding distribution data for each client
        for k in range(n_clients):
            data, _ = generate_data(dist_list[k], taus[k], ET, mu=mus[k])
            clients_data.append(data)

        # TODO：这里只能接受均值回归 ？
        # global_true_beta = 0.0  # Can only accept median
        global_true_beta = solve_global_beta(clients_data, taus)
    
    # Choose data processing mode
    if mode == 'global':
        # 1) Merge and shuffle global data
        data_global = np.vstack(clients_data)   # shape: (n_clients * ET, p+1)
        rng_state = np.random.RandomState(seed)
        rng_state.shuffle(data_global)

        # 2) Determine per-round batch sizes (total samples seen in each federated round)
        batch_sizes = [em * n_clients for em in Em_list]

        # 3) Choose global tau / r
        tau_global = np.mean(taus) if isinstance(taus, (list, np.ndarray)) else taus
        r_global   = np.mean(client_rs) if isinstance(client_rs, (list, np.ndarray)) else client_rs
        
        # 4) Initialize model and fit 
        model = DPQuantileReg(tau=tau_global, r=r_global, true_beta=global_true_beta,
                              a=a, b=b, c=c, seed=seed,track_history=return_history)
        model.fit_batch(data_global,batch_sizes)

        if return_history:
            return global_true_beta, {"global": model.get_stats_history()}
        else:
            return global_true_beta, model.beta_avg, model.get_variance()

    elif mode == 'federated':
        # Federated training mode: keep client data separate
        model = FedDPQuantileReg(n_clients=n_clients, client_rs=client_rs,taus=taus,
                              true_beta=global_true_beta,use_true_beta_init=use_true_beta_init,
                              a=a, b=b,c=c,seed=seed,track_history=return_history)
        model.fit(clients_data, Em_list)

    if return_history:
        return global_true_beta, model.get_stats_history()
    else:
        return global_true_beta, model.beta_avg, model.get_variance()


@ray.remote
def train_remote(seed, dist_type, taus, client_rs, n_clients, T, E_typ,
                 E_cons,gene_process,mode,use_true_beta_init=False,a=0.51,
                 b=100,c=2,T_mode='rounds'):
    return train(seed, dist_type, taus, client_rs, n_clients, T, E_typ,
                 E_cons,gene_process,mode,use_true_beta_init=use_true_beta_init,a=a, b=b,c=c,
                T_mode=T_mode)


def run_federated_simulation(dist_type, taus, client_rs, n_clients, 
                            T,E_typ, E_cons,gene_process, mode, n_sim,use_true_beta_init=False, base_seed=2025,
                            a=0.51, b=100,c=2,T_mode='rounds'):

    futures = [train_remote.remote(base_seed + i,
            dist_type, taus, client_rs, n_clients, T,
                                   E_typ, E_cons, gene_process, mode,use_true_beta_init=use_true_beta_init,
                                   a=a, b=b, c=c, T_mode=T_mode) for i in range(n_sim)]
    results = ray.get(futures)
    return package_results(results)


@ray.remote
def train_history_remote(seed, dist_type, taus, client_rs, n_clients, T, E_typ,
                 E_cons, gene_process, mode, use_true_beta_init=False, 
                 a=0.51, b=100, c=2, return_history=True,T_mode='rounds'):
    return train(seed, dist_type, taus, client_rs, n_clients, T, E_typ,
                 E_cons, gene_process, mode, use_true_beta_init=use_true_beta_init,
                 a=a, b=b, c=c, return_history=return_history, T_mode=T_mode)

def run_federated_trajectory(dist_type, taus, client_rs, n_clients, 
                            T, E_typ, E_cons, gene_process, mode, use_true_beta_init=False, base_seed=2025,
                            a=0.51, b=100, c=2,T_mode='rounds'):
    """Run a single federated experiment with return_history=True to return the training history."""

    future = train_history_remote.remote(base_seed, dist_type, taus, client_rs, n_clients, T, E_typ,
                E_cons, gene_process, mode, use_true_beta_init=use_true_beta_init,
                a=a, b=b, c=c, return_history=True, T_mode=T_mode)
    result = ray.get(future)
    return result