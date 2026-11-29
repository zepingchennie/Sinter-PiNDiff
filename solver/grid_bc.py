"""Vestigial 2x2 axisymmetric cell grid (radius lx, thickness lz [m] from the YAML). Every cell carries the same
state, so the model is 0-D per case; the grid only shapes the stored fields and feeds the stored Mass and
gbl_porosity.
"""
import jax.numpy as jnp


class gridCylindrical2D():
    """Node coordinates grid_r, grid_z (nx x nz) spanning lx x lz [m], and their spacings grid_dr, grid_dz.
    ny and ly are accepted but not used; grid_vol is not used."""
    def __init__(self, nx, ny, nz, lx=[0,1], ly=[], lz=[0,1]) -> None:

        Grid = {}
        Grid['nx'], Grid['ny'], Grid['nz'] = nx, 0, nz
        Grid['lx'], Grid['ly'], Grid['lz'] = lx, [], lz
        Grid['grid_shape'] = jnp.array((Grid['nx'], Grid['nz']))
        r = jnp.linspace(lx[0], lx[1], Grid['nx'])
        z = jnp.linspace(lz[0], lz[1], Grid['nz'])
        Grid['grid_r'], Grid['grid_z'] = jnp.meshgrid(r, z, indexing='ij')

        Grid['grid_dr'] = jnp.concatenate((Grid['grid_r'][1:2,:]-Grid['grid_r'][0:1,:], 0.5*(Grid['grid_r'][2:,:]-Grid['grid_r'][:-2,:]), Grid['grid_r'][-1:,:]-Grid['grid_r'][-2:-1,:]), axis=0)
        Grid['grid_dz'] = jnp.concatenate((Grid['grid_z'][:,1:2]-Grid['grid_z'][:,0:1], 0.5*(Grid['grid_z'][:,2:]-Grid['grid_z'][:,:-2]), Grid['grid_z'][:,-1:]-Grid['grid_z'][:,-2:-1]), axis=1)

        grid_vol = Grid['grid_dr']*Grid['grid_dz']
        grid_vol = grid_vol.at[0:1,:].set(grid_vol[0:1,:]*0.5)
        grid_vol = grid_vol.at[-1:,:].set(grid_vol[-1:,:]*0.5)
        grid_vol = grid_vol.at[:,0:1].set(grid_vol[:,0:1]*0.5)
        grid_vol = grid_vol.at[:,-1:].set(grid_vol[:,-1:]*0.5)
        Grid['grid_vol'] = grid_vol
        self.Grid_var = Grid

        print("2D Cylindrical grid created with: lx = ",lx," lz = ", lz," grid = ",nx,'x',nz )


class grid(gridCylindrical2D):
    """Grid of sintering cycle iSintering from the YAML (grid_type Cylindrical2D, nx, nz, lx, lz)."""
    def __init__(self, args,iSintering) -> None:
        if args['grid_type'] != 'Cylindrical2D':
            raise ValueError(f"grid_type must be Cylindrical2D, got {args['grid_type']!r}")
        gridCylindrical2D.__init__(self, args['nx'], args['ny'], args['nz'],
                                   args['lx'][iSintering], args['ly'][iSintering], args['lz'][iSintering])
