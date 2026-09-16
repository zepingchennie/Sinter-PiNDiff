import jax
from utils.utils import PyTree
from utils.post import plot_2D, plot_1D, plot_withtime
from utils.post_val import plot_valid_molarity, plot_valid_porosity

def PostProcessor(ccc, args,argsn, params):
    Data_exp = None
    if 'Thorium' == args['ExpData_name']:
        Data_exp = ccc.load_data()
        Data   = ccc.get_IC_BC(argsn, Data_exp = Data_exp)
    else:
        Data   = ccc.get_IC_BC(argsn)

    if not args['gen_syn_data']:
        params_tree = PyTree.set_val(params, val=0)
        Data_tree   = PyTree.set_val(Data, val=None)
        Data_IC_BC  = ccc.get_IC_BC(argsn,Data_exp = Data_exp)
        Datat_tree  = PyTree.set_val(Data_IC_BC['store_keys'], val=0)
        Datamt = jax.vmap(ccc.multi_sintering_scan, in_axes=(params_tree, Data_tree), out_axes=(Datat_tree))(params, Data)
        Datat = PyTree.extract(Datamt, n=0)
    else:
        Datat = ccc.multi_sintering_scan(params, Data)

    Datat['grid_x']=Data['grid_r']
    Datat['grid_z']=Data['grid_z']
    # plot_2D(args,Datat,tsteps = 6, Var_name='porosity')
    # plot_2D(args,Datat,tsteps = 6, Var_name='molarity')
    plot_1D(args,Datat,tsteps = 6, case = 0, Var_name='porosity')
    plot_1D(args,Datat,tsteps = 6, case = 0, Var_name='molarity')
    plot_1D(args,Datat,tsteps = 6, case = 0, Var_name='Deff')
    plot_withtime(args,Datat, cases=[0,1,2,3,4,5,6,7,8,9])
    # plot_valid_molarity(args,Datat)
    # plot_valid_porosity(args,Datat)

    print(Datat['Mass'][-1,0,0], jax.numpy.mean(Datat['density'][-1,0]))