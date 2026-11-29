"""Models, parameters, optimizers and optimizer states of Sinter-PiNDiff and the Classical fit, stacked over the
ensemble members (leading axis of length no_of_models).
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pickle

from solver.NN_solver.k_g_NN import MLP_Net as kGMLP_Net
from solver.NN_solver.D_rho_NN import MLP_Net as DRHOMLP_Net
from utils.utils import PyTree
from solver.labels import cv_holdout

def classical_T_ref(args):
    """Centering temperature [K] of the classical Arrhenius fit: 1/mean(1/T) over the training conditions
    (the loss weighs each case equally), which decouples the fitted prefactor from Q."""
    with open(f"{args['in_dir']}/Exp_data_{args['ExpData_name']}/{args['pkl_name']}.pkl", 'rb') as f:
        data = pickle.load(f)
    holdout = cv_holdout(args)    # a CV fold's held-out case is not a training condition
    T = np.array([data[case]['Temperature'] for case in data['cases_train'] if case not in holdout]) + 273.   # the model uses T[C] + 273
    T_ref = float(1.0/np.mean(1.0/T))
    print(f"Classical fit: T_ref = 1/mean(1/T_train) = {T_ref:.1f} K")
    return T_ref


def Initializer(args):
    """Build the closure networks and, for every ensemble member, the parameters and optimizer states.

    Returns (models, opt_fu, params, mask_ud, opt_state):
        models:    {'k_g', 'D_rho'}: the Sinter-PiNDiff closure networks; empty for the Classical fit.
        params:    {'Phy': Classical-fit parameters, 'NN': closure weights, 'UQ': vestigial, 'norm': input scalings},
                   every leaf with a leading member axis. 'Phy' and 'NN' have a 'value' and an 'order' entry.
        opt_fu:    optimizer update functions, one per params group and entry.
        mask_ud:   multiplies the 'Phy' gradients (1 = trained, 0 = frozen).
        opt_state: optimizer states, same layout as opt_fu.
    """

    ############################## Physical para ############################################

    # Classical Arrhenius parameters, value * 10**order (utils.get_params). Built for every model and stored at
    # every time node (D0_param, Q_rho_param, k0_param, Q_G_param), but trained only in the Classical fit
    # (learn_Para); otherwise they keep the YAML guesses.
    Phyparams = {'value':{ 'k0': args['k_coeff'], 'Q_G': args['Q_G_coeff'], 'D_rho': args['D0_coeff'], 'Q_rho': args['Q_rho_coeff']},
                'order': { 'k0': args['k_order'], 'Q_G': args['Q_G_order'], 'D_rho': args['D0_order'], 'Q_rho': args['Q_rho_order']}}
    # gradient mask of 'Phy': 1 = trained, 0 = frozen
    mask_ud   = {'value':{ 'k0': 1, 'Q_G': 1, 'D_rho': 1, 'Q_rho': 1 },
                'order':{ 'k0': 0,  'Q_G': 0, 'D_rho': 0, 'Q_rho': 0 }}
    if args['learn_Para']:
        # Classical effective-parameter fit: dopant slopes of ln-prefactor (a, per mol%^0.5) and of
        # activation energy (b, J/mol per mol%^0.5, stored x1e5). They start at 0 and stay 0 when x_dopant = 0.
        for name, order in [('a_D', 0.), ('b_D', 5.), ('a_k', 0.), ('b_k', 5.)]:
            Phyparams['value'][name], Phyparams['order'][name] = 0., order
            mask_ud['value'][name],   mask_ud['order'][name]   = 1, 0
        # prefactors span orders of magnitude: fit their log10 scale ('order'), not the linear 'value'
        for name in ['D_rho', 'k0']:
            mask_ud['value'][name],   mask_ud['order'][name]   = 0, 1
        # the closures are centered at T_ref (params['norm']['T_ref']): convert the YAML prefactor guesses D0, k0 to D, k at T_ref
        T_ref = classical_T_ref(args)
        for pre, Q in [('D_rho', 'Q_rho'), ('k0', 'Q_G')]:
            Phyparams['order'][pre] -= Phyparams['value'][Q]*10**Phyparams['order'][Q] / (args['Ru']*T_ref*np.log(10.))

    ############################### NN-Model ################################################
    models = {}

    # layers = [number of inputs, hidden widths..., 1 output] of NN_utils.MLP (ELU activations)
    if args['learn_Nk_g']:
        k_in = closure_inputs(args, args['rho_in_k'])
        models['k_g'] = kGMLP_Net(layers = [len(k_in),32,8,1], inputs = k_in)

    if args['learn_ND_rho']:
        D_in = closure_inputs(args, args['rho_in_D'])
        models['D_rho'] = DRHOMLP_Net(layers = [len(D_in),64,16,1], inputs = D_in)


    ############################### UQ (vestigial) ##########################################

    # The 'ale' parameter is not in the loss (zero gradient), so it stays 1; kept for the checkpoint layout.
    UQparams = {'value':{'ale': 1.e0}}

    ############################# Optimizer #################################################

    #----------------------------- Phy -------------------------------------------------
    # Built for every model, but stepped only in the Classical fit (learn_Para; Trainer.var_list).
    opt2p  = optax.cosine_decay_schedule(0.01, decay_steps=args['nepoch'], alpha=0.1)
    Pvopt  = optax.sgd(learning_rate=opt2p)
    if args['learn_Para']:
        # Classical fit: Adam, cosine decay 1e-2 -> 1e-3 (fixed; the YAML lr is not used)
        Pvopt = optax.adam(learning_rate=opt2p, eps=1e-30)

    # Phy 'order' entries: SGD with learning rate 0, i.e. not trained, except in the Classical fit (Adam below)
    Poopt = optax.sgd(learning_rate=0)
    if args['learn_Para']:
        Poopt = optax.adam(learning_rate=opt2p, eps=1e-30)   # trains log10 scale ('order') of D0 and k0

    #----------------------------- NN -------------------------------------------------
    # Adam, cosine decay from lr to lr*lr_alpha over nepoch (lr, lr_alpha from input/case_setup*.yaml)
    opt2n  = optax.cosine_decay_schedule(args['lr'], decay_steps=args['nepoch'], alpha=args['lr_alpha'])
    Nvopt  = optax.adam(learning_rate=opt2n, eps=1e-30)     # eps ~ 0: step independent of the gradient scale

    # NN 'order' entries (0., not used by the closures): SGD with learning rate 0; kept for the checkpoint layout
    Noopt = optax.sgd(learning_rate=0)

    #----------------------------- UQ (vestigial) ---------------------------------------
    # SGD on a one-cycle schedule; the 'ale' gradient is 0, so the parameter does not change
    opt2a  = optax.cosine_onecycle_schedule(transition_steps=args['nepoch'], peak_value=0.01,
                                            pct_start=0.50, div_factor=100., final_div_factor=100.)
    Uvopt  = optax.sgd(learning_rate=opt2a)


    ############################### Model-para ################################################
    Phyparams  = [Phyparams for _ in range(args['no_of_models'])]
    if args['learn_Para']:
        # multi-start: member 0 starts at the YAML guess, the others at random perturbations of it
        rng = np.random.default_rng(args['seed'])
        for n in range(1, args['no_of_models']):
            v, o = dict(Phyparams[0]['value']), dict(Phyparams[0]['order'])
            o['D_rho'] += rng.uniform(-1, 1);       o['k0']  += rng.uniform(-1, 1)    # +-1 decade
            v['Q_rho'] *= rng.uniform(0.75, 1.25);  v['Q_G'] *= rng.uniform(0.75, 1.25)
            Phyparams[n] = {'value': v, 'order': o}
    UQparams   = [UQparams  for _ in range(args['no_of_models'])]
    NNparams   = [{'value':{}, 'order':{}} for _ in range(args['no_of_models'])]
    Popt_state = [{'value':{}, 'order':{}} for _ in range(args['no_of_models'])]
    Nopt_state = [{'value':{}, 'order':{}} for _ in range(args['no_of_models'])]
    Uopt_state = [{'value':{}} for _ in range(args['no_of_models'])]

    key = jax.random.PRNGKey(args['seed'])
    for n in range(args['no_of_models']):
        key, subkey = jax.random.split(key)

        # both closures of a member are initialized from the same subkey
        if args['learn_Nk_g']:
            NNparams[n] = models['k_g'].get_NNparams(NNparams[n], key=subkey)

        if args['learn_ND_rho']:
            NNparams[n] = models['D_rho'].get_NNparams(NNparams[n], key=subkey)

        #----------------------------- Phy -------------------------------------------------
        Popt_state[n]['value'] = Pvopt.init(Phyparams[n]['value'])
        Popt_state[n]['order'] = Poopt.init(Phyparams[n]['order'])

        #----------------------------- NN --------------------------------------------------
        Nopt_state[n]['value'] = Nvopt.init(NNparams[n]['value'])
        Nopt_state[n]['order'] = Noopt.init(NNparams[n]['order'])
        #----------------------------- UQ (vestigial) --------------------------------------
        Uopt_state[n]['value'] = Uvopt.init(UQparams[n]['value'])
    #----------------------------------------------------------------------------------

    NNparams   = PyTree.stack(NNparams)
    Phyparams  = PyTree.stack(Phyparams)
    UQparams   = PyTree.stack(UQparams)
    Popt_state = PyTree.stack(Popt_state)
    Nopt_state = PyTree.stack(Nopt_state)
    Uopt_state = PyTree.stack(Uopt_state)

    #----------------------------------------------------------------------------------
    params_orders = get_params_orders(args)
    if args['learn_Para']:
        params_orders['T_ref'] = jnp.full((args['no_of_models'],), T_ref)

    #----------------------------------------------------------------------------------
    params          = { 'Phy':Phyparams, 'NN':NNparams, 'UQ':UQparams, 'norm':params_orders}
    opt_fu          = { 'Phy':{'value':jax.tree_util.Partial(Pvopt.update), 'order':jax.tree_util.Partial(Poopt.update)},
                        'NN': {'value':jax.tree_util.Partial(Nvopt.update), 'order':jax.tree_util.Partial(Noopt.update)},
                        'UQ':{'value':jax.tree_util.Partial(Uvopt.update)}}
    opt_state       = { 'Phy':Popt_state, 'NN': Nopt_state, 'UQ':Uopt_state}

    return models,opt_fu,params,mask_ud,opt_state


def closure_inputs(args, use_rho):
    """Inputs of a Sinter-PiNDiff closure: T, rho (unless YAML rho_in_D / rho_in_k is False), and the dopant
    content x for the doped materials (Han, Laha), fed as sqrt(x/x_dopant_order) (NN_utils.dopant_input).
    Order fixed: (T, rho, x)."""
    if not isinstance(use_rho, bool):
        raise ValueError(f"rho_in_D / rho_in_k must be True or False, got {use_rho!r}")
    return ['T'] + (['rho'] if use_rho else []) + (['x'] if args['ExpData_name'] in ('Laha', 'Han') else [])


def get_params_orders(args):
    """Input-normalization orders (params['norm']), shared by Sinter-PiNDiff and the MLP/ResNet baselines.

    T_order:        network temperature input T[K]/T_order (1000).
    density_order:  density scale (1).
    grain_order:    grain-size scale [m] of the MLP/ResNet grain input and of the MLP grain output.
    x_dopant_order: dopant scale [mol%] of the input sqrt(x/x_dopant_order): 10 for CaO-ThO2 (up to 8.8 mol% CaO),
                    1 for Al-ZnO (up to 1.2 mol% Al); MgO has x = 0.

    Returned stacked along a leading ensemble axis of length args['no_of_models']. A new material needs its own
    entry here.
    """
    if args['ExpData_name'] not in ('Laha', 'Han', 'Gupta'):
        raise ValueError(f"no input-normalization orders for ExpData_name {args['ExpData_name']!r}: add them in "
                         "solver/initializer.py, get_params_orders")
    if args['ExpData_name'] == 'Laha':
        params_orders = {'T_order': 1e3,
                        'grain_order': 1e-6,
                        'density_order': 1e0,
                        'x_dopant_order': 1e1}
    if args['ExpData_name'] == 'Han':
        params_orders = {'T_order': 1e3,
                        'grain_order': 1e-6,
                        'density_order': 1e0,
                        'x_dopant_order': 1e0}
    if args['ExpData_name'] == 'Gupta':
        params_orders = {'T_order': 1e3,
                        'grain_order': 1e-5,
                        'density_order': 1e0,
                        'x_dopant_order': 1e0}
    return PyTree.combine_copy(params_orders, args['no_of_models'])
