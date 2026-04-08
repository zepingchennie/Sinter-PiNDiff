import time

from utils.utils import EmbeddingParser
from solver.initializer import Initializer, Opt_Initializer
from solver.trainer import Trainer
from solver.grad_optimizer import Optimizer
from utils.postprocessor import PostProcessor
from jax import config
config.update("jax_enable_x64", True)

args = EmbeddingParser().parse()  
args['Adj'] = True
argsn = {}
for member in args: 
    if not isinstance(args[member], str):
        argsn[member] = args[member]

starttime = time.time()


if not args['gen_syn_data']:
    models,opt_fu,params,mask_ud,opt_state = Initializer(args)
else:
    models,opt_fu,params={},{},{}

if args['optimize'] and not args['train_model']:
    if args['opt_method'] == 'grad_opt':
        param_IC_BC,opt_fu,opt_state = Opt_Initializer(args)
        opt = Optimizer(args,models,opt_fu)
        params, _ = opt.load_model(args, argsn['epochstart'])
        param_IC_BC = opt.optimize_receipe(args,argsn,param_IC_BC, params,opt_state,mask_ud)
    else:
        opt = Optimizer(args,models,opt_fu)
        params, _ = opt.load_model(args, argsn['epochstart'])
        params = opt.grid_serach_receipe(args,argsn, params)
else:
    ccc = Trainer(args,models,opt_fu)
    if not args['gen_syn_data']: 
        if argsn['epochstart']>0:
            params, opt_state = ccc.load_model(args, argsn['epochstart'])
        if args['train_model']:
            params = ccc.train(args,argsn, params,opt_state,mask_ud)
        else: 
            params = ccc.test(args,argsn, params)
    else:
        params = ccc.gen_syn_data(args,argsn, params)
    # PostProcessor(ccc, args,argsn, params)

endtime = time.time()
print("time = ",time.strftime("%H:%M:%S", time.gmtime(endtime - starttime)))