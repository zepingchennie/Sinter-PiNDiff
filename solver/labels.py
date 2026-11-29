"""Observation data and training loss.

Each data class reads input/Exp_data_<ExpData_name>/<pkl_name>.pkl, a dict {case: {...}, 'cases_train': [...],
'cases_test': [...]}, and adds to every case
    x_dopant, x_base   dopant and base-oxide content [mol%]; x_base is stored in the rollouts only, not a model input,
    rho_t, grain_t     observation rows [t, value, w1, w2, i]: t [s], density (fraction of theoretical) or grain
                       size [m], and the time-grid interval i holding t with the linear-interpolation weights w1, w2
                       on its end nodes (utils.obs_interval). The first row of each is t = 0 (the initial state).
plus 'case_list' (the case names in pickle order), and saves the result as checkpoints/data_train.hdf5 or
data_test.hdf5. The three classes differ only in the composition columns they read.

The loss is a sum over cases of the per-case normalized MSE of density and of grain size, t = 0 rows included.
"""
import jax.numpy as jnp
import pickle

from utils.utils import time_grid, obs_interval


class Laha_data():
    """CaO-doped ThO2 (Laha & Das 1971): x_dopant = mol% CaO."""
    def __init__(self, args) -> None:
        self.time = time_grid(args)                     # log-graded grid (utils.time_grid)
        pkl_file  = args['in_dir']+"/Exp_data_"+args['ExpData_name']+"/"+args['pkl_name']+".pkl"
        with open(pkl_file, 'rb') as handle:
            Data_Exp = pickle.load(handle)
        print("loading "+args['ExpData_name']+" data")
        case_list = []
        for case in Data_Exp.keys():
            if 'train' not in case and 'test' not in case:     # skips the split lists cases_train, cases_test
                case_list.append(case)
                rho_t = []
                grain_t = []
                for idx, t_exp in enumerate(Data_Exp[case]['time_rho']):
                    # composition of the case (set again for every observation, same value)
                    Data_Exp[case]['x_dopant'] = Data_Exp[case]['mol% CaO']
                    Data_Exp[case]['x_base'] = Data_Exp[case]['mol% ThO2']
                    if t_exp <= args['nSec'][0]:
                        i, w1, w2 = obs_interval(self.time, t_exp)
                        rho = float(Data_Exp[case]['rho'][idx])
                        rho_t.append([t_exp, rho, w1, w2, i])   # i: grid interval holding t_exp
                    else:
                        raise ValueError(f"observation at t = {t_exp} s is after nSec = {args['nSec'][0]} s")

                Data_Exp[case]['rho_t'] = jnp.array(rho_t)

                if 'grain' in Data_Exp[case].keys():
                    for idx, t_exp in enumerate(Data_Exp[case]['time_grain']):
                        if t_exp <= args['nSec'][0]:
                            i, w1, w2 = obs_interval(self.time, t_exp)
                            if t_exp == 0:   # t = 0 row = the initial state: always the model's G0 (YAML grain0)
                                Data_Exp[case]['grain'][idx] = float(args['grain0'])
                            grain = float(Data_Exp[case]['grain'][idx])
                            grain_t.append([t_exp, grain, w1, w2, i])
                        else:
                            raise ValueError(f"observation at t = {t_exp} s is after nSec = {args['nSec'][0]} s")

                if 'grain' in Data_Exp[case].keys():
                    Data_Exp[case]['grain_t'] = jnp.array(grain_t)

        Data_Exp['case_list'] = case_list
        self.num_case = len(Data_Exp['case_list'])

        self.Data_Exp = Data_Exp
        save_data(args, Data_Exp)


    def err_with_observables(self, params, Datat, Data_Exp):
        """Loss of one member's rollout Datat. Data_Exp = {0..N-1: case dict} (Trainer.extract_exp); position caseM
        indexes the case axis of Datat. Per case: mean((obs - pred)^2) / mean(obs^2) for density (gbl_density) and
        grain size (mean over the grid cells), pred interpolated in time at the observation times; summed over
        cases. params is not used."""
        err_grain,err_rho = 0,0
        for caseM, caseE in enumerate(Data_Exp.keys()):
            rho_exp   = Data_Exp[caseE]['rho_t'][:,1]
            t_sim_idx = Data_Exp[caseE]['rho_t'][:,4].astype(int)
            w1,w2     = Data_Exp[caseE]['rho_t'][:,2], Data_Exp[caseE]['rho_t'][:,3]
            rho_M = Datat['gbl_density'][:,caseM]
            rho_pred = w1*rho_M[t_sim_idx]\
                     + w2*rho_M[t_sim_idx+1]
            err_rho += jnp.mean(jnp.square(rho_exp - rho_pred)) / jnp.mean(jnp.square(rho_exp))

            if 'grain_t' in Data_Exp[caseE].keys():
                grain_exp = Data_Exp[caseE]['grain_t'][:,1]
                t_sim_idx = Data_Exp[caseE]['grain_t'][:,4].astype(int)
                w1,w2     = Data_Exp[caseE]['grain_t'][:,2], Data_Exp[caseE]['grain_t'][:,3]
                grain_M   = jnp.mean(Datat['grain'][:,caseM], axis=(1,2))
                grain_pred = w1*grain_M[t_sim_idx]\
                           + w2*grain_M[t_sim_idx+1]
                err_grain += jnp.mean(jnp.square(grain_exp - grain_pred)) / jnp.mean(jnp.square(grain_exp))

        err = err_rho + err_grain
        return {'err_total':err,'err_grain':err_grain,'err_rho':err_rho}


class Han_data():
    """Al-doped ZnO (Han et al. 2001): x_dopant = mol% Al."""
    def __init__(self, args) -> None:
        self.time = time_grid(args)                     # log-graded grid (utils.time_grid)
        pkl_file  = args['in_dir']+"/Exp_data_"+args['ExpData_name']+"/"+args['pkl_name']+".pkl"
        with open(pkl_file, 'rb') as handle:
            Data_Exp = pickle.load(handle)
        print("loading "+args['ExpData_name']+" data")
        case_list = []
        for case in Data_Exp.keys():
            if 'cases' not in case:     # skips the split lists cases_train, cases_test
                Data_Exp[case]['x_dopant'] = Data_Exp[case]['mol% Al']
                Data_Exp[case]['x_base'] = Data_Exp[case]['mol% ZnO']
                case_list.append(case)
                rho_t = []
                grain_t = []
                for idx, t_exp in enumerate(Data_Exp[case]['time_rho']):
                    if t_exp <= args['nSec'][0]:
                        i, w1, w2 = obs_interval(self.time, t_exp)
                        rho = float(Data_Exp[case]['rho'][idx])
                        rho_t.append([t_exp, rho, w1, w2, i])   # i: grid interval holding t_exp
                    else:
                        raise ValueError(f"observation at t = {t_exp} s is after nSec = {args['nSec'][0]} s")

                Data_Exp[case]['rho_t'] = jnp.array(rho_t)

                if 'grain' in Data_Exp[case].keys():
                    for idx, t_exp in enumerate(Data_Exp[case]['time_grain']):
                        if t_exp <= args['nSec'][0]:
                            i, w1, w2 = obs_interval(self.time, t_exp)
                            if t_exp == 0:   # t = 0 row = the initial state: always the model's G0 (YAML grain0)
                                Data_Exp[case]['grain'][idx] = float(args['grain0'])
                            grain = float(Data_Exp[case]['grain'][idx])
                            grain_t.append([t_exp, grain, w1, w2, i])
                        else:
                            raise ValueError(f"observation at t = {t_exp} s is after nSec = {args['nSec'][0]} s")

                if 'grain' in Data_Exp[case].keys():
                    Data_Exp[case]['grain_t'] = jnp.array(grain_t)

        Data_Exp['case_list'] = case_list
        self.num_case = len(Data_Exp['case_list'])

        self.Data_Exp = Data_Exp
        save_data(args, Data_Exp)


    def err_with_observables(self, params, Datat, Data_Exp):
        """Loss of one member's rollout Datat. Data_Exp = {0..N-1: case dict} (Trainer.extract_exp); position caseM
        indexes the case axis of Datat. Per case: mean((obs - pred)^2) / mean(obs^2) for density (gbl_density) and
        grain size (mean over the grid cells), pred interpolated in time at the observation times; summed over
        cases. params is not used."""
        err_grain,err_rho = 0,0
        for caseM, caseE in enumerate(Data_Exp.keys()):
            rho_exp   = Data_Exp[caseE]['rho_t'][:,1]
            t_sim_idx = Data_Exp[caseE]['rho_t'][:,4].astype(int)
            w1,w2     = Data_Exp[caseE]['rho_t'][:,2], Data_Exp[caseE]['rho_t'][:,3]
            rho_M = Datat['gbl_density'][:,caseM]
            rho_pred = w1*rho_M[t_sim_idx]\
                     + w2*rho_M[t_sim_idx+1]
            err_rho += jnp.mean(jnp.square(rho_exp - rho_pred)) / jnp.mean(jnp.square(rho_exp))

            if 'grain_t' in Data_Exp[caseE].keys():
                grain_exp = Data_Exp[caseE]['grain_t'][:,1]
                t_sim_idx = Data_Exp[caseE]['grain_t'][:,4].astype(int)
                w1,w2     = Data_Exp[caseE]['grain_t'][:,2], Data_Exp[caseE]['grain_t'][:,3]
                grain_M   = jnp.mean(Datat['grain'][:,caseM], axis=(1,2))
                grain_pred = w1*grain_M[t_sim_idx]\
                           + w2*grain_M[t_sim_idx+1]
                err_grain += jnp.mean(jnp.square(grain_exp - grain_pred)) / jnp.mean(jnp.square(grain_exp))

        err = err_rho + err_grain
        return {'err_total':err,'err_grain':err_grain,'err_rho':err_rho}

class Gupta_data():
    """MgO (Gupta 1971): undoped, x_dopant = 0."""
    def __init__(self, args) -> None:
        self.time = time_grid(args)                     # log-graded grid (utils.time_grid)
        pkl_file  = args['in_dir']+"/Exp_data_"+args['ExpData_name']+"/"+args['pkl_name']+".pkl"
        with open(pkl_file, 'rb') as handle:
            Data_Exp = pickle.load(handle)
        print("loading "+args['ExpData_name']+" data")
        case_list = []
        for case in Data_Exp.keys():
            if 'cases' not in case:     # skips the split lists cases_train, cases_test
                Data_Exp[case]['x_dopant'] = 0
                Data_Exp[case]['x_base'] = Data_Exp[case]['mol% MgO']
                case_list.append(case)
                rho_t = []
                grain_t = []
                for idx, t_exp in enumerate(Data_Exp[case]['time_rho']):
                    if t_exp <= args['nSec'][0]:
                        i, w1, w2 = obs_interval(self.time, t_exp)
                        rho = float(Data_Exp[case]['rho'][idx])
                        rho_t.append([t_exp, rho, w1, w2, i])   # i: grid interval holding t_exp
                    else:
                        raise ValueError(f"observation at t = {t_exp} s is after nSec = {args['nSec'][0]} s")

                Data_Exp[case]['rho_t'] = jnp.array(rho_t)

                if 'grain' in Data_Exp[case].keys():
                    for idx, t_exp in enumerate(Data_Exp[case]['time_grain']):
                        if t_exp <= args['nSec'][0]:
                            i, w1, w2 = obs_interval(self.time, t_exp)
                            if t_exp == 0:   # t = 0 row = the initial state: always the model's G0 (YAML grain0)
                                Data_Exp[case]['grain'][idx] = float(args['grain0'])
                            grain = float(Data_Exp[case]['grain'][idx])
                            grain_t.append([t_exp, grain, w1, w2, i])
                        else:
                            raise ValueError(f"observation at t = {t_exp} s is after nSec = {args['nSec'][0]} s")

                if 'grain' in Data_Exp[case].keys():
                    Data_Exp[case]['grain_t'] = jnp.array(grain_t)

        Data_Exp['case_list'] = case_list
        self.num_case = len(Data_Exp['case_list'])

        self.Data_Exp = Data_Exp
        save_data(args, Data_Exp)


    def err_with_observables(self, params, Datat, Data_Exp):
        """Loss of one member's rollout Datat. Data_Exp = {0..N-1: case dict} (Trainer.extract_exp); position caseM
        indexes the case axis of Datat. Per case: mean((obs - pred)^2) / mean(obs^2) for density (gbl_density) and
        grain size (mean over the grid cells), pred interpolated in time at the observation times; summed over
        cases. params is not used."""
        err_grain,err_rho = 0,0
        for caseM, caseE in enumerate(Data_Exp.keys()):
            rho_exp   = Data_Exp[caseE]['rho_t'][:,1]
            t_sim_idx = Data_Exp[caseE]['rho_t'][:,4].astype(int)
            w1,w2     = Data_Exp[caseE]['rho_t'][:,2], Data_Exp[caseE]['rho_t'][:,3]
            rho_M = Datat['gbl_density'][:,caseM]
            rho_pred = w1*rho_M[t_sim_idx]\
                     + w2*rho_M[t_sim_idx+1]
            err_rho += jnp.mean(jnp.square(rho_exp - rho_pred)) / jnp.mean(jnp.square(rho_exp))

            if 'grain_t' in Data_Exp[caseE].keys():
                grain_exp = Data_Exp[caseE]['grain_t'][:,1]
                t_sim_idx = Data_Exp[caseE]['grain_t'][:,4].astype(int)
                w1,w2     = Data_Exp[caseE]['grain_t'][:,2], Data_Exp[caseE]['grain_t'][:,3]
                grain_M   = jnp.mean(Datat['grain'][:,caseM], axis=(1,2))
                grain_pred = w1*grain_M[t_sim_idx]\
                           + w2*grain_M[t_sim_idx+1]
                err_grain += jnp.mean(jnp.square(grain_exp - grain_pred)) / jnp.mean(jnp.square(grain_exp))

        err = err_rho + err_grain
        return {'err_total':err,'err_grain':err_grain,'err_rho':err_rho}

def cv_holdout(args):
    """Cases named in args['cv_holdout'] (comma-separated string; '' or missing = none)."""
    return [case for case in str(args.get('cv_holdout') or '').split(',') if case]


def save_data(args, Data_Exp):
    """Pickle (despite the .hdf5 extension) the loaded cases to checkpoints/data_train.hdf5 (train mode) or
    checkpoints/data_test.hdf5 (test mode, and the tracking pickle of solver/tracking.py)."""
    if args['train_model'] is True:
        name="data_train"
    else:
        name="data_test"
    print("Saving Data")
    path = args['out_dir']+"/checkpoints/"+name+".hdf5"
    with open(path, 'wb') as file:
        pickle.dump(Data_Exp, file)



class label_data_n_loss():
    """Data and loss of the material args['ExpData_name'] (Laha, Han or Gupta, matched as a substring).
    In train mode the cv_holdout cases are dropped from the data."""

    def __init__(self, args) -> None:
        assert(args['ExpData_name'] != False), 'Specify ExpData_name (Gupta, Han or Laha) in the setup file'
        if 'Laha' in args['ExpData_name']:
            self.instance = Laha_data(args)
        if 'Han' in args['ExpData_name']:
            self.instance = Han_data(args)
        if 'Gupta' in args['ExpData_name']:
            self.instance = Gupta_data(args)

        # Cross-validation fold: drop the held-out cases from the training data. Training only, so
        # test mode on the case_comb pickle still evaluates every case.
        holdout = cv_holdout(args)
        if holdout and args['train_model']:
            Data_Exp = self.instance.Data_Exp
            missing = [case for case in holdout if case not in Data_Exp['case_list']]
            if missing:
                raise ValueError(f"cv_holdout cases {missing} are not in {args['pkl_name']}")
            for case in holdout:
                del Data_Exp[case]
                Data_Exp['case_list'].remove(case)
            self.instance.num_case = len(Data_Exp['case_list'])
            save_data(args, Data_Exp)
            print(f"cv_holdout: training on {Data_Exp['case_list']} without {holdout}")

    def load_data(self):
        return self.instance.Data_Exp

    def err_with_observables(self, params, Datat, Data_Exp):
        """Training loss: sum over cases of the per-case normalized MSE (data classes above). Used by every trainer
        and by the tracker."""
        return self.instance.err_with_observables(params, Datat, Data_Exp)