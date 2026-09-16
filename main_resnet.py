import time

from utils.utils import EmbeddingParser
from solver.trainer_ResNet import Initializer_ResNet, Trainer_ResNet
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
    models,opt_fu,params,mask_ud,opt_state = Initializer_ResNet(args)
else:
    models,opt_fu,params={},{},{}

if args['optimize'] and not args['train_model']:
    # Optimizer step skipped in pure ResNet baseline
    print("Optimization procedure skipped for ResNet baseline.")
else:
    ccc = Trainer_ResNet(args,models,opt_fu)
    if not args['gen_syn_data']: 
        if argsn['epochstart']>0:
            params, opt_state = ccc.load_model(args, argsn['epochstart'])
        if args['train_model']:
            params = ccc.train(args,argsn, params,opt_state,mask_ud)
        else: 
            params = ccc.test(args,argsn, params)
    else:
        print("Synthetic data generation for ResNet baseline not implemented.")
        # params = ccc.gen_syn_data(args,argsn, params)

endtime = time.time()
print("time = ",time.strftime("%H:%M:%S", time.gmtime(endtime - starttime)))
