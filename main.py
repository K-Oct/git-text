import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class Wave3D:
    def __init__(self, nx, ny, nz, dx, dy, dz, dt, velocity):
        """
        Initialize 3D wave equation solver
        
        Parameters:
        nx, ny, nz: grid dimensions
        dx, dy, dz: grid spacing
        dt: time step
        velocity: wave velocity (constant)
        """
        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx, self.dy, self.dz = dx, dy, dz
        self.dt = dt
        self.v = velocity
        
        # Courant stability condition
        self.r2 = (velocity * dt) ** 2
        self.check_stability()
        
        # Initialize wavefields
        self.u = np.zeros((nx, ny, nz))      # current time
        self.u_prev = np.zeros((nx, ny, nz)) # previous time
        self.u_next = np.zeros((nx, ny, nz)) # next time
        
    def check_stability(self):
        """Check CFL stability condition"""
        r = self.v * self.dt / np.sqrt(1/self.dx**2 + 1/self.dy**2 + 1/self.dz**2)
        if r > 1.0:
            print(f"Warning: Courant number = {r:.4f} > 1.0, solution may be unstable")
    
    def add_source(self, t, source_pos, source_freq=5.0, source_type='ricker'):
        """
        Add seismic source (Ricker wavelet or Gaussian)
        
        Parameters:
        t: current time
        source_pos: (ix, iy, iz) source position
        source_freq: dominant frequency
        source_type: 'ricker' or 'gaussian'
        """
        ix, iy, iz = source_pos
        
        if source_type == 'ricker':
            # Ricker wavelet
            t0 = 1.0 / source_freq
            pi_freq = np.pi * source_freq
            source_val = (1 - 2 * (pi_freq * (t - t0)) ** 2) * np.exp(-(pi_freq * (t - t0)) ** 2)
        else:
            # Gaussian
            t0 = 1.0 / source_freq
            source_val = np.exp(-((t - t0) ** 2) / (2 * (0.1 / source_freq) ** 2))
        
        self.u[ix, iy, iz] = source_val
    
    def step(self):
        """
        Perform one time step using finite difference scheme
        3D wave equation: ∂²u/∂t² = v²(∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z²)
        """
        for i in range(1, self.nx - 1):
            for j in range(1, self.ny - 1):
                for k in range(1, self.nz - 1):
                    # Laplacian operator
                    laplacian = (
                        (self.u[i+1, j, k] - 2*self.u[i, j, k] + self.u[i-1, j, k]) / (self.dx**2) +
                        (self.u[i, j+1, k] - 2*self.u[i, j, k] + self.u[i, j-1, k]) / (self.dy**2) +
                        (self.u[i, j, k+1] - 2*self.u[i, j, k] + self.u[i, j, k-1]) / (self.dz**2)
                    )
                    
                    # Update equation: u_n+1 = 2u_n - u_n-1 + (v*dt)²*∇²u_n
                    self.u_next[i, j, k] = (
                        2 * self.u[i, j, k] - self.u_prev[i, j, k] + 
                        self.r2 * laplacian
                    )
        
        # Update fields
        self.u_prev = self.u.copy()
        self.u = self.u_next.copy()
        self.u_next = np.zeros((self.nx, self.ny, self.nz))
    
    def simulate(self, num_steps, source_pos, source_freq=5.0):
        """
        Run forward simulation
        
        Parameters:
        num_steps: number of time steps
        source_pos: (ix, iy, iz) source position
        source_freq: dominant frequency
        """
        snapshots = []
        
        for n in range(num_steps):
            t = n * self.dt
            self.add_source(t, source_pos, source_freq)
            self.step()
            
            if n % max(1, num_steps // 10) == 0:
                snapshots.append(self.u.copy())
                print(f"Step {n}/{num_steps}, t={t:.4f}s, max u={np.max(np.abs(self.u)):.6f}")
        
        return snapshots

def main():
    """Main forward modeling simulation"""
    # Grid parameters
    nx, ny, nz = 40, 40, 40
    dx = dy = dz = 0.1  # 10 cm grid spacing
    dt = 0.002          # 2 ms time step
    velocity = 3000.0   # 3000 m/s
    
    # Create solver
    solver = Wave3D(nx, ny, nz, dx, dy, dz, dt, velocity)
    
    # Source position (center of grid)
    source_pos = (nx // 2, ny // 2, nz // 2)
    
    # Run simulation
    print("Starting 3D wave equation forward modeling...")
    snapshots = solver.simulate(num_steps=100, source_pos=source_pos, source_freq=5.0)
    
    # Visualization
    fig = plt.figure(figsize=(12, 4))
    
    for idx, snapshot in enumerate([snapshots[0], snapshots[len(snapshots)//2], snapshots[-1]]):
        ax = fig.add_subplot(1, 3, idx + 1)
        
        # Show z-slice at middle depth
        im = ax.imshow(snapshot[:, :, nz // 2], cmap='RdBu_r', 
                       vmin=-np.max(np.abs(snapshot)), vmax=np.max(np.abs(snapshot)))
        ax.set_title(f'Snapshot {idx}')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig('wave3d_forward.png', dpi=150)
    print("Simulation completed! Plot saved as 'wave3d_forward.png'")

if __name__ == "__main__":
    main()
