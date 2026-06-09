from util_fdp import *
import ray

"""
Main code: Identical distribution
"""
#%%
# ray.init(runtime_env={"working_dir": "."})  # Set working directory
ray.init(address="local", runtime_env={"working_dir": "."})
os.makedirs("output", exist_ok=True)

dist_type = 'normal'
gene_process = 'homo' # 'hete' / 'hete_d'
T_mode='samples'  # samples / rounds
n_sim = 1000
seed = 42
a=0.51; b=100; c=20


# Setting：Ts、tauss、client_rss、Es
Ts = [10000, 50000] if T_mode == 'samples' else [5000,10000]
n_clients = 10

tauss = [
    [0.5] * n_clients,
    np.linspace(0.3, 0.5, n_clients).tolist(),
    np.linspace(0.5, 0.8, n_clients).tolist()
]

client_rss = [
    [0.25] * n_clients,
    np.linspace(0.25, 0.9, n_clients).tolist(),
    [0.9] * n_clients
]
rs_names = [0.25,'hetero',0.9]
# Es = [1, 5,'log']
Es = [1]
nn_ct = len(Ts)*len(tauss)*len(client_rss)*len(Es)

# Initialize result storage dictionaries
cvgdict = {}
msedict = {}

# %%
# Federated simulation
mode='federated' # federated / global

ct = 0
for T in Ts:
    # Initialize dictionary level for current T
    cvgdict[T] = {};msedict[T] = {}
    for i,taus in enumerate(tauss):
        # Initialize dictionary level for current quantiles
        cvgdict[T][i] = {};msedict[T][i] = {}
        for name_idx, client_rs in enumerate(client_rss):
            name = rs_names[name_idx]
            cvgdict[T][i][name] = {};msedict[T][i][name] = {}
            for E in Es:
                E_typ = 'log' if E == 'log' else 'cons'
                t1 = time.time()
                fed_results = run_federated_simulation(
                    dist_type=dist_type,taus=taus,
                    client_rs=client_rs,n_clients=n_clients,
                    T=T,E_typ=E_typ,E_cons=E,gene_process=gene_process,mode=mode,
                    n_sim=n_sim,base_seed=seed,a=a, b=b,c=c,
                T_mode=T_mode)
                # Analyze results
                z_score = 6.753 if E == 'log' else 6.74735
                output = analyze_results(fed_results,z_score=z_score)
                cvg = output['coverage'];mse = output['mse']

                # Store results
                cvgdict[T][i][name][E] = cvg;msedict[T][i][name][E] = mse
                t2 = time.time()
                ct += 1
                save_pickle(cvgdict, f'output/case_{dist_type}_{mode}_{T_mode}_{gene_process}_cvg.pkl')
                save_pickle(msedict, f'output/case_{dist_type}_{mode}_{T_mode}_{gene_process}_mse.pkl')
                print(f'Ts:{T} taus:{taus} rs_name:{name} E:{E} TC:{(t2-t1)/60:.2f}min LTC:{(t2-t1)*(nn_ct-ct)/60:.2f}min')
                
ray.shutdown()


# %%
# # Global simulation
# mode='global'
# ct = 0
# E_typ = 'cons'
# E = 1

# for T in Ts:
#     # Initialize dictionary level for current T
#     cvgdict[T] = {};msedict[T] = {}
#     for i,taus in enumerate(tauss):
#         # Initialize dictionary level for current quantiles
#         cvgdict[T][i] = {};msedict[T][i] = {}
#         for name_idx, client_rs in enumerate(client_rss):
#             name = rs_names[name_idx]
#             cvgdict[T][i][name] = {};msedict[T][i][name] = {}

#             t1 = time.time()
#             fed_results = run_federated_simulation(
#                 dist_type=dist_type,taus=taus,
#                 client_rs=client_rs,n_clients=n_clients,
#                 T=T,E_typ=E_typ,E_cons=E,gene_process=gene_process,mode=mode,
#                 n_sim=n_sim,base_seed=seed,a=a, b=b,c=c,
#             T_mode=T_mode)
#             # Analyze results
#             output = analyze_results(fed_results,z_score=6.74735)
#             cvg = output['coverage'];mse = output['mse']

#             # Store results
#             cvgdict[T][i][name][E] = cvg;msedict[T][i][name][E] = mse
#             t2 = time.time()
#             ct += 1
#             save_pickle(cvgdict, f'output/case_{dist_type}_{mode}_{T_mode}_{gene_process}_cvg.pkl')
#             save_pickle(msedict, f'output/case_{dist_type}_{mode}_{T_mode}_{gene_process}_mse.pkl')
#             print(f'Ts:{T} taus:{taus} rs_name:{name} E:{E} TC:{(t2-t1)/60:.2f}min LTC:{(t2-t1)*(nn_ct-ct)/60:.2f}min')
                
# ray.shutdown()