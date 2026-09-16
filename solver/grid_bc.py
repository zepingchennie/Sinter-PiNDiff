import jax.numpy as jnp
import jax
import numpy as np

tol = 1e-6


class gridCartesian():
    def __init__(self, nx, ny, nz=0, lx=[0,1], ly=[0,1], lz=[0,1]) -> None:

        self.nx, self.ny, self.nz = nx, ny, nz

        x = jnp.linspace(lx[0], lx[1], self.nx)
        y = jnp.linspace(ly[0], ly[1], self.ny)

        if nz!=0:
            z = jnp.linspace(lz[0], lz[1], self.nz)
            self.grid_x, self.grid_y, self.grid_z = jnp.meshgrid(x, y, z, indexing='ij')
            self.grid_dx = jnp.concatenate((self.grid_x[1:2,:,:]-self.grid_x[0:1,:,:], 0.5*(self.grid_x[2:,:,:]-self.grid_x[:-2,:,:]), self.grid_x[-1:,:,:]-self.grid_x[-2:-1,:,:]), axis=0)
            self.grid_dy = jnp.concatenate((self.grid_y[:,1:2,:]-self.grid_y[:,0:1,:], 0.5*(self.grid_y[:,2:,:]-self.grid_y[:,:-2,:]), self.grid_y[:,-1:,:]-self.grid_y[:,-2:-1,:]), axis=1)
            self.grid_dz = jnp.concatenate((self.grid_z[:,:,1:2]-self.grid_z[:,:,0:1], 0.5*(self.grid_z[:,:,2:]-self.grid_z[:,:,:-2]), self.grid_z[:,:,-1:]-self.grid_z[:,:,-2:-1]), axis=2)
            self.grid_shape = self.nx, self.ny, self.nz
            print("Cartesian grid created with: lx = ",lx," ly = ",ly," lz = ", lz," grid = ",nx,'x',ny,'x',nz )
        else:
            self.grid_x, self.grid_y = jnp.meshgrid(x, y, indexing='ij')
            self.grid_dx = jnp.concatenate((self.grid_x[1:2,:]-self.grid_x[0:1,:], 0.5*(self.grid_x[2:,:]-self.grid_x[:-2,:]), self.grid_x[-1:,:]-self.grid_x[-2:-1,:]), axis=0)
            self.grid_dy = jnp.concatenate((self.grid_y[:,1:2]-self.grid_y[:,0:1], 0.5*(self.grid_y[:,2:]-self.grid_y[:,:-2]), self.grid_y[:,-1:]-self.grid_y[:,-2:-1]), axis=1)
            self.grid_shape = self.nx, self.ny, self.nz
            print("Cartesian grid created with: lx = ",lx," ly = ",ly," grid = ",nx,'x',ny )

    # def grid_shape(self):
    #     if self.nz != 0:
    #         return self.nx, self.ny, self.nz
    #     else:
    #         return self.nx, self.ny



class gridCylindrical():
    def __init__(self, nx, ny, nz, lx=[0,1], ly=[0,1], lz=[0,1]) -> None:
        deg = ly[1]
        self.nx, self.ny, self.nz = nx, ny, nz
        self.grid_shape = self.nx, self.ny, self.nz
        r = jnp.linspace(lx[0], lx[1], self.nx)
        z = jnp.linspace(lz[0], lz[1], self.nz)
        t = jnp.linspace(0, 2*jnp.pi/360. *deg, self.ny)
        self.grid_r, self.grid_t, self.grid_z = jnp.meshgrid(r, t, z, indexing='ij')
        
        self.grid_dr = jnp.concatenate((self.grid_r[1:2,:,:]-self.grid_r[0:1,:,:], 0.5*(self.grid_r[2:,:,:]-self.grid_r[:-2,:,:]), self.grid_r[-1:,:,:]-self.grid_r[-2:-1,:,:]), axis=0)
        self.grid_dt = jnp.concatenate((self.grid_t[:,1:2,:]-self.grid_t[:,0:1,:], 0.5*(self.grid_t[:,2:,:]-self.grid_t[:,:-2,:]), self.grid_t[:,-1:,:]-self.grid_t[:,-2:-1,:]), axis=1)
        self.grid_dz = jnp.concatenate((self.grid_z[:,:,1:2]-self.grid_z[:,:,0:1], 0.5*(self.grid_z[:,:,2:]-self.grid_z[:,:,:-2]), self.grid_z[:,:,-1:]-self.grid_z[:,:,-2:-1]), axis=2)

        x_grid = np.zeros_like(self.grid_r)
        y_grid = np.zeros_like(self.grid_r)
        for i, t_deg in enumerate(t):
            x_grid[:,i] = self.grid_r[:,i]*np.cos(t_deg)
            y_grid[:,i] = self.grid_r[:,i]*np.sin(t_deg)

        self.grid_x = jnp.asarray(x_grid)
        self.grid_y = jnp.asarray(y_grid)
        # self.grid_dx = jnp.concatenate((self.grid_x[1:2,:,:]-self.grid_x[0:1,:,:], 0.5*(self.grid_x[2:,:,:]-self.grid_x[:-2,:,:]), self.grid_x[-1:,:,:]-self.grid_x[-2:-1,:,:]), axis=0)
        # self.grid_dy = jnp.concatenate((self.grid_y[:,1:2,:]-self.grid_y[:,0:1,:], 0.5*(self.grid_y[:,2:,:]-self.grid_y[:,:-2,:]), self.grid_y[:,-1:,:]-self.grid_y[:,-2:-1,:]), axis=1)

        print("Cylindrical grid created with: lx = ",lx," angle = ",deg," lz = ", lz," grid = ",nx,'x',ny,'x',nz )

    def make_Cartesian_convention(self):
        
        self.grid_px = self.grid_x
        self.grid_py = self.grid_y
        self.grid_pz = self.grid_z
        self.grid_x = self.grid_r
        self.grid_y = jnp.multiply(self.grid_t,self.grid_px)
        self.grid_dx = self.grid_dr
        self.grid_dy = jnp.multiply(self.grid_dt,self.grid_px)

    def get_id(self, i,j,k):
        return i + self.nx*j+self.nx*self.ny*k

    def get_idx(self, id):
        k = id // (self.nx*self.ny)
        j = (id-k*self.nx*self.ny) // (self.nx)
        i = (id-k*self.nx*self.ny-j*self.nx)
        return i, j, k

    # def grid_shape(self):
    #     return self.nx, self.ny, self.nz


class gridCylindrical2D():
    def __init__(self, nx, ny, nz, lx=[0,1], ly=[], lz=[0,1]) -> None:
        pass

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

class grid(gridCartesian, 
           gridCylindrical,
           gridCylindrical2D):
    def __init__(self, args,iSintering) -> None:

        if args['grid_type'] =='Cylindrical2D':
            gridCylindrical2D.__init__(self,    args['nx'],       args['ny'],       args['nz'], 
                                                args['lx'][iSintering], args['ly'][iSintering], args['lz'][iSintering])
        elif args['grid_type'] =='Cartesian':
            gridCartesian.__init__(self,        args['nx'],       args['ny'],       args['nz'], 
                                                args['lx'][iSintering], args['ly'][iSintering], args['lz'][iSintering])
    

