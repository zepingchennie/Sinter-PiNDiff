import jax
import jax.numpy as jnp
import optax

from solver.NN_solver.k_g_NN import MLP_Net as kGMLP_Net
from solver.NN_solver.D_rho_NN import MLP_Net as DRHOMLP_Net
from solver.NN_solver.SIF_NN import MLP_Net as SIFMLP_Net
from utils.utils import PyTree

def Initializer(args):

    ############################## Physical para ############################################

    Phyparams = {'value':{ 'k0': args['k_coeff'], 'Q_G': args['Q_G_coeff'], 'D_rho': args['D0_coeff'], 'Q_rho': args['Q_rho_coeff']},
                'order': { 'k0': args['k_order'], 'Q_G': args['Q_G_order'], 'D_rho': args['D0_order'], 'Q_rho': args['Q_rho_order']}}
    mask_ud   = {'value':{ 'k0': 1, 'Q_G': 1, 'D_rho': 1, 'Q_rho': 1 },
                'order':{ 'k0': 0,  'Q_G': 0, 'D_rho': 0, 'Q_rho': 0 }}

    ############################### NN-Model ################################################
    models = {}

    input_dim = 4 if args.get('ExpData_name') in ['Laha', 'Han'] else 2

    if args['learn_Nk_g']:
        models['k_g'] = kGMLP_Net(layers = [input_dim,32,8,1], dropout_rate = 0.)

    if args['learn_ND_rho']:
        models['D_rho'] = DRHOMLP_Net(layers = [input_dim,32,8,1], dropout_rate = 0.)
    
    if args['learn_N_SIF']:
        models['SIF'] = SIFMLP_Net(layers = [2,16,8,1], dropout_rate = 0.)


    ############################### Aleotric UQ #############################################

    UQparams = {'value':{'ale': 1.e0}}

    ############################# Optimizer #################################################

    #----------------------------- Phy -------------------------------------------------
    opt1p  = optax.linear_schedule(init_value=1e-10, end_value=1e-10,transition_steps=0)
    opt2p  = optax.cosine_decay_schedule(0.01, decay_steps=args['nepoch'], alpha=0.1)
    opt3p  = optax.join_schedules([opt1p, opt2p], boundaries=[args['train_ord']])
    Pvopt  = optax.sgd(learning_rate=opt3p)

    if args['train_ord'] != 0:
        piecewise_interpolate = optax.piecewise_interpolate_schedule(   interpolate_type="cosine",
                                                                        init_value=2e2,
                                                                        boundaries_and_scales={args['train_ord']:1e-1, args['train_ord']+1:1e-9})
    else:
        piecewise_interpolate = 0
    Poopt = optax.sgd(learning_rate=piecewise_interpolate)

    #----------------------------- NN -------------------------------------------------
    opt1n  = optax.linear_schedule(init_value=1e-10, end_value=1e-10,transition_steps=0)
    opt2n  = optax.cosine_decay_schedule(1e-2, decay_steps=args['nepoch'], alpha=1e-1)
    opt3n  = optax.join_schedules([opt1n, opt2n], boundaries=[args['train_ord']])
    Nvopt  = optax.adam(learning_rate=opt3n, eps=1e-30)

    if args['train_ord'] != 0:
        piecewise_interpolate = optax.piecewise_interpolate_schedule(   interpolate_type="cosine",
                                                                        init_value=5e0,
                                                                        boundaries_and_scales={args['train_ord']:1e-1, args['train_ord']+1:1e-9})
    else:
        piecewise_interpolate = 0
    Noopt = optax.sgd(learning_rate=piecewise_interpolate)

    #----------------------------- Aleotric UQ ------------------------------------------
    opt2a  = optax.cosine_onecycle_schedule(transition_steps=args['nepoch'], peak_value=0.01,
                                            pct_start=0.50, div_factor=100., final_div_factor=100.)
    Uvopt  = optax.sgd(learning_rate=opt2a)


    # ############################### Model-para ################################################
    Phyparams  = [Phyparams for _ in range(args['no_of_models'])]
    UQparams   = [UQparams  for _ in range(args['no_of_models'])]
    NNparams   = [{'value':{}, 'order':{}} for _ in range(args['no_of_models'])]
    Popt_state = [{'value':{}, 'order':{}} for _ in range(args['no_of_models'])]
    Nopt_state = [{'value':{}, 'order':{}} for _ in range(args['no_of_models'])]
    Uopt_state = [{'value':{}} for _ in range(args['no_of_models'])]

    key = jax.random.PRNGKey(args['seed'])
    for n in range(args['no_of_models']):
        key, subkey = jax.random.split(key)

        if args['learn_Nk_g']:
            NNparams[n] = models['k_g'].get_NNparams(NNparams[n], key=subkey)

        if args['learn_ND_rho']:
            NNparams[n] = models['D_rho'].get_NNparams(NNparams[n], key=subkey)

        if args['learn_N_SIF']:
            NNparams[n] = models['SIF'].get_NNparams(NNparams[n], key=subkey)
    
        #----------------------------- Phy -------------------------------------------------
        Popt_state[n]['value'] = Pvopt.init(Phyparams[n]['value'])
        Popt_state[n]['order'] = Poopt.init(Phyparams[n]['order'])

        #----------------------------- NN --------------------------------------------------
        Nopt_state[n]['value'] = Nvopt.init(NNparams[n]['value'])
        Nopt_state[n]['order'] = Noopt.init(NNparams[n]['order'])
        #----------------------------- Aleotric UQ -----------------------------------------
        Uopt_state[n]['value'] = Uvopt.init(UQparams[n]['value'])
    #----------------------------------------------------------------------------------

    NNparams   = PyTree.stack(NNparams)
    Phyparams  = PyTree.stack(Phyparams)
    UQparams   = PyTree.stack(UQparams)
    Popt_state = PyTree.stack(Popt_state)
    Nopt_state = PyTree.stack(Nopt_state)
    Uopt_state = PyTree.stack(Uopt_state)

    #----------------------------------------------------------------------------------
    if args['ExpData_name'] == 'Laha':
        params_orders = {'T_order': 1e3,
                        'Por_order': 1e-1,
                        'grain_order': 1e-6,
                        'density_order': 1e0,
                        'x_dopant_order': 1e1,
                        'x_base_order': 1e2}
    if args['ExpData_name'] == 'Han':
        params_orders = {'T_order': 1e3,
                        'Por_order': 1e-1,
                        'grain_order': 1e-6,
                        'density_order': 1e0,
                        'x_dopant_order': 1e0,
                        'x_base_order': 1e2}        
    if args['ExpData_name'] == 'Gupta':
        params_orders = {'T_order': 1e3,
                        'Por_order': 1e-1,
                        'grain_order': 1e-5,
                        'density_order': 1e0,
                        'x_dopant_order': 1e0,
                        'x_base_order': 1e2}                                            
    if args['ExpData_name'] == 'ND':
        params_orders = {'T_order': 1e3,#sum(args['Temperature'])/len(args['Temperature']),
                        'Por_order': 1e-1,
                        'grain_order': 1e-7,
                        'density_order': 1e0,
                        'ramp_order': 50.}
    params_orders =PyTree.combine_copy(params_orders, args['no_of_models'])

    #----------------------------------------------------------------------------------S
    params          = { 'Phy':Phyparams, 'NN':NNparams, 'UQ':UQparams, 'norm':params_orders}
    opt_fu          = { 'Phy':{'value':jax.tree_util.Partial(Pvopt.update), 'order':jax.tree_util.Partial(Poopt.update)},       
                        'NN': {'value':jax.tree_util.Partial(Nvopt.update), 'order':jax.tree_util.Partial(Noopt.update)},       
                        'UQ':{'value':jax.tree_util.Partial(Uvopt.update)}}
    opt_state       = { 'Phy':Popt_state, 'NN': Nopt_state, 'UQ':Uopt_state}
        
    return models,opt_fu,params,mask_ud,opt_state

def Opt_Initializer(args):
    ord=dict(Temperature = 1e3)
    
    bound=dict(Temperature = (args['T_bound'][0]/ord['Temperature'],args['T_bound'][1]/ord['Temperature']))
    

    param_IC_BC_batch = []
    for i in range(len(args['opt_res_time'])):
        param_IC_BC = dict(para_norm=dict(Temperature = args['opt_Temperature'][i] / ord['Temperature'],),
                            ord=ord, bound=bound)   
        param_IC_BC_batch.append(param_IC_BC) 
    
    
    lr=0.1
    alpha = 0.1
    opt1  = optax.cosine_decay_schedule(lr, decay_steps=args['nepoch']//2, alpha=alpha)
    opt2  = optax.linear_schedule(init_value=lr*alpha, end_value=lr*alpha,transition_steps=0)
    opt3n  = optax.join_schedules([opt1, opt2], boundaries=[args['nepoch']//2])
    opt_fu = optax.adam(learning_rate=opt3n)      
    
    opt_state = opt_fu.init(param_IC_BC['para_norm'])      
    
    
    return param_IC_BC_batch,opt_fu.update,opt_state

