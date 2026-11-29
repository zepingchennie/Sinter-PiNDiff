"""Train or test the MLP baseline: a direct map (t, T, x, rho0, G0) -> (rho, G) at every time-grid node
(solver/NN_solver/mlp_solver.py).

Settings come from input/case_setup.yaml and input/case_setup_<ExpData_name>.yaml, overridden by --set KEY=VALUE.
Run from the repository root (paths are built from the working directory), e.g.

    python main_mlp.py --set ExpData_name=Gupta --set outFile_name=<name>

Results go to output/output_MLP_<outFile_name>/, with the same files as main.py.
"""
import time

from utils.utils import EmbeddingParser
from solver.trainer_mlp import Initializer_MLP, Trainer_MLP
# float64 for every computation (set before any array is created), so the saved pickles hold float64 arrays
from jax import config
config.update("jax_enable_x64", True)

args = EmbeddingParser().parse()
# argsn: the non-string settings. They enter the jitted solver as entries of Data (get_IC_BC), and jitted
# functions do not take strings.
argsn = {}
for member in args:
    if not isinstance(args[member], str):
        argsn[member] = args[member]

starttime = time.time()

models,opt_fu,params,mask_ud,opt_state = Initializer_MLP(args)
ccc = Trainer_MLP(args,models,opt_fu)     # the trainer: data, solver, training and test loops
# epochstart > 0: start from checkpoints/Model_epoch<epochstart>.hdf5. Test mode evaluates it; train mode resumes
# training up to nepoch (needs epochstart < nepoch; TrainLoss then holds the resumed epochs only).
if argsn['epochstart']>0:
    params, opt_state = ccc.load_model(args, argsn['epochstart'])
if args['train_model']:
    params = ccc.train(args,argsn, params,opt_state,mask_ud)
else:
    params = ccc.test(args,argsn, params)

endtime = time.time()
print("time = ",time.strftime("%H:%M:%S", time.gmtime(endtime - starttime)))
