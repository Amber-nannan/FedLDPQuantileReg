import numpy as np
from DPQuantileReg import DPQuantileReg

class FedDPQuantileReg(DPQuantileReg):
    """Federated Differential Privacy Quantile Regression"""
    
    def __init__(self, n_clients=1, pk=None, client_rs=None,
                 taus=0.5, **kwargs):
        super().__init__(**kwargs)
        self.n_clients = n_clients
        self.pk_init = pk
        self.global_beta_avg_history = {}   
        self.global_variance_history = {}
        
        # Handle clients' privacy parameters
        self.taus = [taus] * n_clients if isinstance(taus, (int, float)) else taus
        self.client_rs = ([self.r] * n_clients if client_rs is None
                     else [self.r] * n_clients if isinstance(client_rs, (int, float))
                     else client_rs)
        
        if len(self.client_rs) != n_clients:
            raise ValueError("Length of client_rs must match n_clients")
        self.clients = [self._create_client(i) for i in range(self.n_clients)]
        
        np.random.seed(self.seed)
        if self.true_beta is None:  # TODO：real case 这里可能会有问题
            raise ValueError("FedDPQuantileReg requires self.true_beta to determine beta dimension") 
        beta_init = np.random.normal(0, 1, size=len(self.true_beta))   # Random initial value

        for client in self.clients:
            client.reset(beta_init)    # Same random initial value for each machine
            
    def _lr_schedule(self,step,c0=2,a=0.51,b=100):
        """
        Learning rate schedule
        """
        lr = c0 / (step**a + b)  # lr = c0 / (step**a + 500)
        return lr

    def _create_client(self, client_idx):
        """Create client instance (with independent privacy parameters)"""
        tau_avg = np.mean(self.taus)
        return DPQuantileReg(tau=tau_avg, r=self.client_rs[client_idx],
                          true_beta=self.true_beta,
                         use_true_beta_init=self.use_true_beta_init)

    def _get_batch(self, client_idx,Em=1):
        """Get client data batch"""
        try:
            # ################################################################
            # n = self.data_lengths[client_idx]  # 使用预先计算的长度
            # b = int(max(1, np.floor(0.01 * n))) 
            # return [next(self.data_streams[client_idx]) for _ in range(Em * b)]  
            # ################################################################
            return [next(self.data_streams[client_idx]) for _ in range(Em)]  
        except StopIteration:
            return None

    def _aggregate(self, params):
        """Parameter aggregation (default FedAvg)"""
        return np.average(params, weights=self.pk, axis=0)

    def fit(self,clients_data,Em_list,warm_up=0.05):
        self.Em_list = Em_list
        self.reset()
        self.data_lengths = [len(data) for data in clients_data]
        self.data_streams = [iter(data) for data in clients_data]
        self.pk = self.pk_init if self.pk_init else np.ones(self.n_clients)/self.n_clients

        """Federated training main loop"""
        M = len(self.Em_list)
        warm_up_em = int(np.sum(Em_list) * warm_up)
        for m in range(M):
            m_prime = m - warm_up_em if m > warm_up_em else 0
            Em = self.Em_list[m]
            # Parallel local updates
            client_params = []
            for c in range(self.n_clients):
                batch = self._get_batch(c,Em)
                if batch is None:  # Data exhausted
                    return 0
                
                client = self.clients[c]
                for data in batch:
                    x, y = data[:-1], data[-1]
                    delta = client._compute_gradient(x, y)
                    lr = self._lr_schedule(m_prime + 1,c0=self.c0,a=self.a,b=self.b) 
                    client._update_estimator(delta, lr/Em)
                    client._update_stats()
                
                client_params.append(client.beta_est)

            # Global aggregation and update
            global_est = self._aggregate(client_params)
            self._sync_global_state(global_est)

    def _sync_global_state(self, global_est):
        """Synchronize global state"""
        # Update server state
        self.n += 1
        prev_weight = (self.n - 1) / self.n
        self.beta_avg = prev_weight * self.beta_avg + global_est / self.n
        
        # Update variance statistics
        Em = self.Em_list[self.n-1]
        term = self.n**2 / Em
        self.v_a += term * (self.beta_avg**2)
        self.v_b += term * self.beta_avg
        self.v_q += term * np.ones_like(self.v_q)
        self.v_s += 1 / Em
        
        # Record global beta_avg and variance statistics (using clients[0].n as index)
        if self.track_history:
            local_n = self.clients[0].n
            self.global_beta_avg_history[local_n] = self.beta_avg
            self.global_variance_history[local_n] = self.get_variance()
        
        # Synchronize to all clients
        for client in self.clients:
            client.beta_est = global_est
            client.beta_avg = self.beta_avg
    
    def get_stats_history(self):
        """Get the history of beta_avg and variance statistics"""
        if not self.track_history:
            return None
            
        # Return local client beta_avg history
        local_stats = {f"client_{i}": client.beta_avg_history for i, client in enumerate(self.clients)}
        
        # Return global beta_avg and variance history
        global_stats = {
            "global_beta_avg": self.global_beta_avg_history,
            "global_variance": self.global_variance_history
        }
        
        return {
            "local": local_stats,
            "global": global_stats
        }