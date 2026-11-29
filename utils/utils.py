"""Settings parser (YAML files and --set overrides), the shared time grid, and pickle/pytree helpers.

Every *.hdf5 file a run saves is a pickle, not an HDF5 file. Model_epoch*, Datamt*, TrainLoss and data_train/data_test
hold jax arrays in float64; unpickling them gives float32 arrays unless jax_enable_x64 is set (JAX_ENABLE_X64=1, or
jax.config.update("jax_enable_x64", True) before loading).
"""
import argparse
import errno
import functools
import os
import pickle
import sys
from types import SimpleNamespace
from typing import List

import jax
import jax.numpy as jnp
import numpy as np
import yaml

# Paths are built from the working directory: run the scripts from the repository root.
HOME = os.getcwd()


def time_grid(args, iSintering=0):
    """Node times [s] of one sintering cycle: nsteps explicit Euler steps (nsteps + 1 nodes) over [0, nSec], with
        t_n = t0 * ((1 + nSec/t0)**(n/nsteps) - 1),   i.e.  dt_n proportional to t_n + t0.
    This is the dt ~ G^3 shape of cubic coarsening (G^3 = G0^3 + 3kt): small steps while densification is fast,
    steps proportional to t once grains coarsen. Same grid for every model and case of a material.
    iSintering indexes the cycles listed in args['nSec']; every configuration has one cycle."""
    t_end, t0, n = float(args['nSec'][iSintering]), float(args['t0']), int(args['nsteps'])
    t = t0 * ((1.0 + t_end / t0) ** (np.arange(n + 1) / n) - 1.0)
    t[-1] = t_end
    return t


def obs_interval(time, t_obs):
    """Grid interval [time[i], time[i+1]] holding the observation time t_obs, and the linear-interpolation weights
    (w1 on time[i], w2 on time[i+1]) used by the loss."""
    i = int(np.clip(np.searchsorted(time, t_obs, side='right') - 1, 0, len(time) - 2))
    w2 = (t_obs - time[i]) / (time[i + 1] - time[i])
    return i, 1.0 - w2, w2


def apply_overrides(args, overrides, known=None):
    """Apply `--set KEY=VALUE` overrides. VALUE is parsed as YAML; a string that float() accepts (e.g. '3e-3',
    which PyYAML keeps as a string) becomes a float.
    With `known` (the YAML keys), an unknown KEY is an error, so a misspelled or removed setting is not silently
    ignored."""
    for kv in overrides:
        key, sep, val = kv.partition('=')
        if not sep or not key.strip():
            raise ValueError(f"--set expects KEY=VALUE, got {kv!r}")
        if known is not None and key.strip() not in known:
            raise KeyError(f"--set {key.strip()}: not a key of input/case_setup*.yaml")
        val = yaml.safe_load(val)
        if isinstance(val, str):
            try:
                val = float(val)
            except ValueError:
                pass
        args[key.strip()] = val


class EmbeddingParser(argparse.ArgumentParser):
    """Settings: input/case_setup.yaml, then input/case_setup_<ExpData_name>.yaml, then the command-line overrides
    --set KEY=VALUE (the only command-line option)."""
    def __init__(self):
        super().__init__(description='Train or test the sintering models (Sinter-PiNDiff, Classical, MLP, ResNet). '
                                     'Settings come from input/case_setup.yaml and '
                                     'input/case_setup_<ExpData_name>.yaml; --set overrides them.')
        self.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE',
                          help='override a YAML key after the YAML files are read (repeatable), '
                               'e.g. --set ExpData_name=Gupta --set lr=3e-3')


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

    def parse(self, args: List = None) -> dict:
        """Read the command line and the YAML files, check the settings (check_settings), and create the output
        folders.

        Args:
            args (List, optional): explicit argument list; None reads sys.argv.

        Returns:
            dict of settings, with in_dir, out_dir = output/output_<Model>_<outFile_name>, plot_dir, pred_dir,
            val_dir and ckpt_dir added. <Model> follows the entry script (see below).
        """
        if args:
            args = self.parse_args(args=args)
        else:
            args = self.parse_args()
        args = vars(args)
        overrides = args.pop('overrides')   # list of str; must not reach argsn (jit inputs)

        args['in_dir']   = os.path.join(HOME, "input")

        # read parameters from case_setup.yaml file.
        # PyYAML (YAML 1.1) reads 1.0e3 (no exponent sign) and 1e-3 (no dot) as strings. A string value containing
        # '.' is converted to float (1.0e3 -> 1000.0); other strings, 1e-3 included, stay strings, and a string
        # setting that contains '.' but is not a number raises ValueError.
        case_setup_params = SimpleNamespace(**yaml.load(open(args['in_dir']+"/case_setup.yaml"), Loader=yaml.FullLoader))
        for member in case_setup_params.__dict__:
            if isinstance(case_setup_params.__dict__[member], str):
                if '.' in case_setup_params.__dict__[member]:
                    case_setup_params.__dict__[member] = float(case_setup_params.__dict__[member])
            args[member] = case_setup_params.__dict__[member]
        known = set(args)                   # case_setup.yaml keys
        apply_overrides(args, overrides)    # so --set ExpData_name=... picks the per-material YAML

        if args['ExpData_name']:
            # per-material settings; same string-to-float rule as above
            case_setup_params = SimpleNamespace(**yaml.load(open(args['in_dir']+"/case_setup_"+args['ExpData_name']+".yaml"), Loader=yaml.FullLoader))
            for member in case_setup_params.__dict__:
                if isinstance(case_setup_params.__dict__[member], str):
                    if '.' in case_setup_params.__dict__[member]:
                        case_setup_params.__dict__[member] = float(case_setup_params.__dict__[member])
                args[member] = case_setup_params.__dict__[member]
                known.add(member)
        apply_overrides(args, overrides, known)    # CLI overrides win over both YAML files

        # The model follows the entry script (main.py, main_mlp.py, main_resnet.py); main.py with learn_Para alone
        # is the Classical fit.
        script_name = os.path.basename(sys.argv[0]).replace('.py', '')
        if script_name == 'main_mlp':
            model_name = 'MLP'
        elif script_name == 'main_resnet':
            model_name = 'ResNet'
        elif args.get('learn_Para') and not (args.get('learn_ND_rho') or args.get('learn_Nk_g')):
            model_name = 'Classical'    # classical effective-parameter fit
        else:
            model_name = 'PiNDiff'

        # Optimizer: Adam, cosine decay from lr to lr*lr_alpha over nepoch (read as args['lr'], args['lr_alpha']).
        # case_setup.yaml gives scalar defaults; case_setup_<material>.yaml may give one value per model,
        # e.g. lr: {PiNDiff: 1.0e-3, MLP: 1.0e-3, ResNet: 1.0e-3}, resolved here for the script being run.
        # A classical fit (main.py) builds but never steps the network optimizer, so it uses the PiNDiff entry.
        for key in ('lr', 'lr_alpha'):
            if isinstance(args[key], dict):
                lookup = 'PiNDiff' if model_name == 'Classical' else model_name
                if lookup not in args[key]:
                    raise KeyError(f"'{key}' in case_setup_{args['ExpData_name']}.yaml has no entry for {lookup}")
                args[key] = float(args[key][lookup])

        check_settings(args, model_name)
        args['out_dir']  = os.path.join(HOME, "output"+"/output_"+model_name+"_"+args['outFile_name'])
        args['plot_dir'] = os.path.join(args['out_dir'], "plots")
        args['pred_dir'] = os.path.join(args['out_dir'], "plots", "prediction")
        args['val_dir']  = os.path.join(args['out_dir'], "plots", "validation")
        args['ckpt_dir'] = os.path.join(args['out_dir'], "checkpoints")
        if args['epochstart'] > 0:
            # test mode and resumed training start from this checkpoint; checked before any folder is created, so
            # a misspelled outFile_name does not leave an empty output folder behind
            ckpt = os.path.join(args['ckpt_dir'], f"Model_epoch{args['epochstart']}.hdf5")
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(
                    f"{ckpt} not found. With epochstart = {args['epochstart']} the run starts from this checkpoint: "
                    f"check outFile_name, ExpData_name and epochstart.")

        self.mkdirs(args['in_dir'])
        self.mkdirs(args['out_dir'])
        self.mkdirs(args['plot_dir'])
        self.mkdirs(args['pred_dir'])
        self.mkdirs(args['val_dir'])
        self.mkdirs(args['ckpt_dir'])

        return args


def check_settings(args, model_name):
    """Raise a ValueError/TypeError with the setting to fix when the settings cannot give a valid run:
    true/false flags that are not booleans, an outFile_name that is not a name, non-integer epochs, a learn_*
    combination that is neither Sinter-PiNDiff nor the Classical fit (main.py), training that would run no epoch, and
    test mode without a checkpoint epoch."""
    for key in ('train_model', 'learn_Nk_g', 'learn_ND_rho', 'learn_Para', 'rho_in_D', 'rho_in_k'):
        if not isinstance(args[key], bool):
            raise TypeError(f"{key} must be True or False, got {args[key]!r}")
    if not isinstance(args['outFile_name'], str) or not args['outFile_name']:
        raise TypeError(f"outFile_name must be a name (a non-empty string), got {args['outFile_name']!r}")
    for key in ('epochstart', 'nepoch'):
        if not isinstance(args[key], int) or isinstance(args[key], bool) or args[key] < 0:
            raise TypeError(f"{key} must be a non-negative integer, got {args[key]!r}")
    if model_name in ('PiNDiff', 'Classical'):
        flags = (args['learn_ND_rho'], args['learn_Nk_g'], args['learn_Para'])
        if flags not in ((True, True, False), (False, False, True)):
            raise ValueError(
                "learn_ND_rho, learn_Nk_g, learn_Para = {}, {}, {}: use True, True, False for Sinter-PiNDiff or "
                "False, False, True for the Classical fit".format(*flags))
    if args['train_model']:
        if args['epochstart'] >= args['nepoch']:
            raise ValueError(f"training runs epochs epochstart + 1 to nepoch, but epochstart = {args['epochstart']} "
                             f"and nepoch = {args['nepoch']}: for test mode set train_model=False")
    elif args['epochstart'] == 0:
        raise ValueError("test mode (train_model False) evaluates checkpoints/Model_epoch<epochstart>.hdf5: set "
                         "epochstart to the epoch of a saved checkpoint, e.g. --set epochstart=1000")


class PyTree():
    """Helpers for pytrees whose leaves carry a leading ensemble-member axis. save and load_model use pickle,
    despite the .hdf5 extension."""

    @staticmethod
    def set_val(pytree, val):
        """The same tree structure with every leaf replaced by val (used for vmap in_axes/out_axes trees)."""
        return jax.tree_util.tree_map(lambda x: val, pytree)

    @staticmethod
    def extract(pytreeb, n):
        """Member n of a stacked pytree."""
        return jax.tree_util.tree_map(lambda x: x[n], pytreeb)

    @staticmethod
    @jax.jit
    def stack(pytree):
        """Stack a list of pytrees (one per member) along a new leading axis."""
        pytreeb   = jax.tree_util.tree_map(lambda x: jax.lax.expand_dims(x,[0]), pytree[0])
        for nM in range(1,len(pytree)):
            pytreeb   = jax.tree_util.tree_map(lambda x,y: jnp.concatenate((x,jax.lax.expand_dims(y,[0])), axis=0), pytreeb, pytree[nM])
        return pytreeb

    @staticmethod
    def combine_copy(pytree, l):
        """Stack l copies of pytree along a new leading axis."""
        pytreeb   = jax.tree_util.tree_map(lambda x: jax.lax.expand_dims(x,[0]), pytree)
        for _ in range(1,l):
            pytreeb   = jax.tree_util.tree_map(lambda x,y: jnp.concatenate((x,jax.lax.expand_dims(y,[0])), axis=0), pytreeb, pytree)
        return pytreeb

    @staticmethod
    def save(pytree, path, name):
        """Pickle pytree to <path>/<name>_pytree.hdf5."""
        print("Saving "+name+" pytree")
        path = path+'/'+name+'_pytree.hdf5'
        with open(path, 'wb') as file:
            pickle.dump(pytree, file)

    @staticmethod
    def load_model(path, name):
        """Unpickle <path>/<name>_pytree.hdf5; prints an error and returns None if the file is missing.
        Arrays saved in float64 load as float32 unless jax_enable_x64 is set."""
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


@functools.partial(jax.jit, static_argnums=(1,))
def get_params(params, name):
    """Classical-fit parameter `name` in SI units: |value| * 10**order (abs keeps D, k and Q positive)."""
    return abs(params['Phy']['value'][name]) *10**(params['Phy']['order'][name])

@jax.jit
def get_gbl_porosity(Data):
    """Stored only (key gbl_porosity). Not a volume average: on the 2x2 grid the end-cell r-weights and the
    2/(R^2 H) factor make it 4 x the cell porosity (1 - rho0, which is not evolved)."""
    gbl_porosity = 2/(Data['lx'][1]*Data['lx'][1]*Data['lz'][1]) * jnp.sum(jnp.sum(Data['porosity']*Data['grid_r']*Data['grid_dr']*Data['grid_dz'], axis=2), axis=1)
    return gbl_porosity
