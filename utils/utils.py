import sys
import os
import jax
import jax.numpy as jnp
from types import SimpleNamespace
import yaml

import argparse
import os, errno, pickle
from typing import List

HOME = os.getcwd()



class EmbeddingParser(argparse.ArgumentParser):
    """Arguments for training embedding models
    """
    def __init__(self):
        super().__init__(description='Arguments for training the embedding models for transformers of physical systems')
        tol = 1e-6
        self.add_argument('--outFile_name', type=str, default='0', help='Name of the case')

        # solver
        self.add_argument('--nHrs', type=float, default=[150], help='no. of hours to run simulation')
        # self.add_argument('--print_dtmin', type=float, default=10, help='print time step in min')
        # self.add_argument('--save_dtmin', type=float, default=10, help='print time step in min')
        # self.add_argument('--timeStepOrder', type=float, default=1, help='time Step Order (options: Euler = 1, RK4 = 4)')
        
        self.add_argument('--gen_syn_data', action='store_true', help='generate synthetic data for traning')
        self.add_argument('--train_model', action='store_true', help='train the model using traning_data ')
        # self.add_argument('--gen_rnd_batch', action='store_true', help='generate synthetic data randomly')

        # Neural network parameters
        self.add_argument('--epochstart', type=int, default=200, help='start at epoch for traning')
        self.add_argument('--nepoch', type=int, default=1000, help='number of epochs for traning')
        # self.add_argument('--lr', type=float, default=1e-2, help='learning rate for traning')
        self.add_argument('--train_ord', type=int, default=0, help='# of epoch to train order')
        self.add_argument('--learn_Nk_g', action='store_true', help='learn Neural network for Diffusion coefficient')
        self.add_argument('--learn_ND_rho', action='store_true', help='learn Neural network for deposition rate')
        self.add_argument('--learn_N_SIF', action='store_true', help='learn Neural network surface area/vol ratio correction')
        self.add_argument('--learn_Para', action='store_true', help='optimise the parameters')
        

    def mkdirs(self, *directories: str) -> None:
        """Makes a directory if it does not exist

        Args:
           directories (str...): a sequence of directories to create

        Raises:
            OSError: if directory cannot be created
        """
        for directory in list(directories):
            try:
                os.makedirs(directory)
            except OSError as e:
                if e.errno != errno.EEXIST:
                    raise

    def parse(self, args:List = None, dirs: bool = True) -> None:
        """Parse program arguments

        Args:
            args (List, optional): Explicit list of arguments. Defaults to None.
            dirs (bool, optional): Make experiment directories. Defaults to True.
        """
        if args:
            args = self.parse_args(args=args)
        else:
            args = self.parse_args()
        args = vars(args)
        # args = {}

        args['in_dir']   = os.path.join(HOME, "input")

        # read parameters from case_setup.yaml file
        case_setup_params = SimpleNamespace(**yaml.load(open(args['in_dir']+"/case_setup.yaml"), Loader=yaml.FullLoader))
        for member in case_setup_params.__dict__:
            if isinstance(case_setup_params.__dict__[member], str):
                if '.' in case_setup_params.__dict__[member]:
                    case_setup_params.__dict__[member] = float(case_setup_params.__dict__[member])
            # if isinstance(case_setup_params.__dict__[member], list):
            #     case_setup_params.__dict__[member] = jnp.array(case_setup_params.__dict__[member])
            args[member] = case_setup_params.__dict__[member]

        if args['ExpData_name']:
            if args['load_syn_data'] == True: print('Warning: The experimental data is not being loaded to train')
            case_setup_params = SimpleNamespace(**yaml.load(open(args['in_dir']+"/case_setup_"+args['ExpData_name']+".yaml"), Loader=yaml.FullLoader))
            for member in case_setup_params.__dict__:
                if isinstance(case_setup_params.__dict__[member], str):
                    if '.' in case_setup_params.__dict__[member]:
                        case_setup_params.__dict__[member] = float(case_setup_params.__dict__[member])
                # if isinstance(case_setup_params.__dict__[member], list):
                #     case_setup_params.__dict__[member] = jnp.array(case_setup_params.__dict__[member])
                args[member] = case_setup_params.__dict__[member]
        
        # try:
        #     os.system("export CUDA_VISIBLE_DEVICES="+str(args['deviceid']))
        # except:
        #     print('devise not assigned')
        # os.system("export XLA_PYTHON_CLIENT_PREALLOCATE=false")

        script_name = os.path.basename(sys.argv[0]).replace('.py', '')
        if script_name == 'main_mlp':
            model_name = 'MLP'
        elif script_name == 'main_resnet':
            model_name = 'ResNet'
        else:
            model_name = 'PiNDiff'

        args['out_dir']  = os.path.join(HOME, "output"+"/output_"+model_name+"_"+args['outFile_name'])
        args['plot_dir'] = os.path.join(args['out_dir'], "plots")
        args['pred_dir'] = os.path.join(args['out_dir'], "plots", "prediction")
        args['val_dir']  = os.path.join(args['out_dir'], "plots", "validation")
        args['ckpt_dir'] = os.path.join(args['out_dir'], "checkpoints")

        self.mkdirs(args['in_dir'])
        self.mkdirs(args['out_dir'])
        self.mkdirs(args['plot_dir'])
        self.mkdirs(args['pred_dir'])
        self.mkdirs(args['val_dir'])
        self.mkdirs(args['ckpt_dir'])
        if args['optimize']:
            if args['opt_method'] == 'grad_opt':      # 'grad_opt', 'grid_search'
                args['opt_grad_dir'] = os.path.join(args['out_dir'], "opt_grad")
                self.mkdirs(args['opt_grad_dir'])
            else:
                args['gridsearch_dir'] = os.path.join(args['out_dir'], "optimize")
                self.mkdirs(args['gridsearch_dir'])


        if args['gen_syn_data']:
            os.system('cp '+args['in_dir']+"/case_setup.yaml "+args['out_dir']+"/case_setup.yaml")

        return args



def printProgressBar(i,max,postText):
    n_bar =20 #size of progress bar
    j= i/max
    sys.stdout.write('\r')
    sys.stdout.write(f"{postText}[{'=' * int(n_bar * j):{n_bar}s}] {int(100 * j)}% ")
    sys.stdout.flush()
    
class PyTree():
    
    @staticmethod
    def set_val(pytree, val):
        return jax.tree_util.tree_map(lambda x: val, pytree)

    @staticmethod
    def extract(pytreeb, n):
        return jax.tree_util.tree_map(lambda x: x[n], pytreeb)

    @staticmethod
    def extract_all(pytreeb):
        l = len(jax.tree_util.tree_leaves(pytreeb)[0])
        return [jax.tree_util.tree_map(lambda x: x[i], pytreeb) for i in range(l)], l

    @staticmethod
    @jax.jit
    def stack(pytree):
        pytreeb   = jax.tree_util.tree_map(lambda x: jax.lax.expand_dims(x,[0]), pytree[0])
        for nM in range(1,len(pytree)):
            pytreeb   = jax.tree_util.tree_map(lambda x,y: jnp.concatenate((x,jax.lax.expand_dims(y,[0])), axis=0), pytreeb, pytree[nM])
        return pytreeb
   
    @staticmethod
    @jax.jit
    def concatenate(pytree,axis=0):
        pytreeb   = jax.tree_util.tree_map(lambda *pt: jnp.concatenate(pt, axis=1), *pytree)
        # for nM in range(1,len(pytree)):
        #     pytreeb   = jax.tree_util.tree_map(lambda x,y: jnp.concatenate((x,jax.lax.expand_dims(y,[0])), axis=0), pytreeb, pytree[nM])
        return pytreeb
    
    @staticmethod
    def combine_copy(pytree, l):
        pytreeb   = jax.tree_util.tree_map(lambda x: jax.lax.expand_dims(x,[0]), pytree)
        for _ in range(1,l):
            pytreeb   = jax.tree_util.tree_map(lambda x,y: jnp.concatenate((x,jax.lax.expand_dims(y,[0])), axis=0), pytreeb, pytree)
        return pytreeb

    @staticmethod
    def random_split_like_tree(rng_key, pytree, treedef=None):
        if treedef is None:
            treedef = jax.tree_structure(pytree)
        keys = jax.random.split(rng_key, treedef.num_leaves)
        return jax.tree_unflatten(treedef, keys)
        
    @staticmethod
    def save(pytree, path, name):
        print("Saving "+name+" pytree")
        path = path+'/'+name+'_pytree.hdf5'
        with open(path, 'wb') as file:
            pickle.dump(pytree, file)

    @staticmethod
    def load_model(path, name):
        print("loading "+name+" parameters")
        try:
            path = path+'/'+name+'_pytree.hdf5'
            with open(path, 'rb') as file:
                pytree = pickle.load(file)
            print('Found '+name+' parameters')
        except FileNotFoundError:
            print('Error: Could not find parameters')
            return
        return  pytree

def dummy_scan_fu(f, init, length):

    def scan_fu(x,_, **args):
        return f(x, **args) , None
    
    return jax.lax.scan(scan_fu, init=init, xs=None, length=length)[0]


import functools
@functools.partial(jax.jit, static_argnums=(1,))
def get_params(params, name):
    return abs(params['Phy']['value'][name]) *10**(params['Phy']['order'][name])

# @jax.jit
def get_Mass(Data, scx, scz):
    Mass = []
    for i in range(len(scx)-1):
        for j in range(len(scz)-1):
            Mass.append(2*jnp.pi * jnp.sum(jnp.sum(Data['density'][:,scx[i]:scx[i+1],scz[j]:scz[j+1]]*
            Data['grid_r'][scx[i]:scx[i+1],scz[j]:scz[j+1]]*
            Data['grid_vol'][scx[i]:scx[i+1],scz[j]:scz[j+1]], axis=2), axis=1))
    Mass = jnp.transpose(jnp.array(Mass))
    return Mass

@jax.jit
def get_gbl_porosity(Data):
    gbl_porosity = 2/(Data['lx'][1]*Data['lx'][1]*Data['lz'][1]) * jnp.sum(jnp.sum(Data['porosity']*Data['grid_r']*Data['grid_dr']*Data['grid_dz'], axis=2), axis=1)
    return gbl_porosity

# @jax.jit
def get_Krxn_pred(params,Data, models):
    Temp   = jnp.arange(1100, 1200)
    rxn_A  = Data['rxn_A']
    rxn_Er = Data['rxn_Er']
    ana    = rxn_A*jnp.exp(-rxn_Er/(Data['Ru']*Temp))
    pred   = models['Krxn'].apply_test(params,Data, Temp)
    return Temp, ana, pred


def get_time_ramp(Data_exp,case):
    if  Data_exp[case]['ramp_rate'] == 0:
        time_ramp = 0
    else:
        time_ramp = (Data_exp[case]['Temperature']-298) / Data_exp[case]['ramp_rate']
    return time_ramp