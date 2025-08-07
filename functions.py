import pyopencl as cl
import numpy as np
import time
import os
import imageio as iio
import pyvista as pv
from scipy.fft import fftn, ifftn


# GPU Context setup
def setup_opencl_context():
    """Setup OpenCL context for AMD GPU"""
    platforms = cl.get_platforms()
    amd_platform = None

    for platform in platforms:
        if 'AMD' in platform.name or 'Advanced Micro Devices' in platform.name:
            amd_platform = platform
            break

    if amd_platform is None:
        print("Warning: AMD platform not found, using default")
        context = cl.create_some_context()
    else:
        devices = amd_platform.get_devices(device_type=cl.device_type.GPU)
        if devices:
            context = cl.Context(devices=[devices[0]])
            print(f"Using AMD GPU: {devices[0].name}")
            # Print device info for optimization
            device = devices[0]
            print(f"Max work group size: {device.max_work_group_size}")
            print(f"Max compute units: {device.max_compute_units}")
            print(f"Local memory size: {device.local_mem_size // 1024} KB")
        else:
            context = cl.create_some_context()

    queue = cl.CommandQueue(context)
    return context, queue


# Optimized GPU OpenCL kernels
CIC_KERNEL_OPTIMIZED = """
__kernel void cic_density(__global const float4* positions,
                         __global const float* masses,
                         __global float* density,
                         const int N_particles,
                         const int grid_size,
                         const float box_size,
                         __local float* local_density) {

    int gid = get_global_id(0);
    int lid = get_local_id(0);
    int group_id = get_group_id(0);
    int local_size = get_local_size(0);

    // Initialize local memory
    int local_grid_elements = 8 * 8 * 8;  // Small local cache
    for (int i = lid; i < local_grid_elements; i += local_size) {
        local_density[i] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (gid >= N_particles) return;

    // Pre-compute constants
    const float inv_cell_size = grid_size / box_size;
    const int grid_size2 = grid_size * grid_size;

    // Load particle data
    float4 pos = positions[gid];
    float mass = masses[gid];

    // Apply periodic boundary conditions
    float x = fmod(pos.x, box_size);
    float y = fmod(pos.y, box_size);
    float z = fmod(pos.z, box_size);

    // Scale to grid coordinates
    float scaled_x = x * inv_cell_size;
    float scaled_y = y * inv_cell_size;
    float scaled_z = z * inv_cell_size;

    int i = (int)floor(scaled_x);
    int j = (int)floor(scaled_y);
    int k = (int)floor(scaled_z);

    // Compute weights once
    float dx = scaled_x - i;
    float dy = scaled_y - j;
    float dz = scaled_z - k;

    float wx0 = 1.0f - dx, wx1 = dx;
    float wy0 = 1.0f - dy, wy1 = dy;
    float wz0 = 1.0f - dz, wz1 = dz;

    // Compute grid indices once
    int i1 = (i + 1) % grid_size;
    int j1 = (j + 1) % grid_size;
    int k1 = (k + 1) % grid_size;

    // Unroll and vectorize 8 contributions
    float contributions[8];
    int indices[8];

    contributions[0] = mass * wx0 * wy0 * wz0;
    contributions[1] = mass * wx1 * wy0 * wz0;
    contributions[2] = mass * wx0 * wy1 * wz0;
    contributions[3] = mass * wx0 * wy0 * wz1;
    contributions[4] = mass * wx1 * wy1 * wz0;
    contributions[5] = mass * wx1 * wy0 * wz1;
    contributions[6] = mass * wx0 * wy1 * wz1;
    contributions[7] = mass * wx1 * wy1 * wz1;

    indices[0] = i * grid_size2 + j * grid_size + k;
    indices[1] = i1 * grid_size2 + j * grid_size + k;
    indices[2] = i * grid_size2 + j1 * grid_size + k;
    indices[3] = i * grid_size2 + j * grid_size + k1;
    indices[4] = i1 * grid_size2 + j1 * grid_size + k;
    indices[5] = i1 * grid_size2 + j * grid_size + k1;
    indices[6] = i * grid_size2 + j1 * grid_size + k1;
    indices[7] = i1 * grid_size2 + j1 * grid_size + k1;

    // Write all contributions
    #pragma unroll 8
    for (int n = 0; n < 8; n++) {
        density[indices[n]] += contributions[n];
    }
}
"""

FORCE_KERNEL_OPTIMIZED = """
__kernel void compute_forces(__global const float4* positions,
                           __global const float* grad_x,
                           __global const float* grad_y, 
                           __global const float* grad_z,
                           __global float4* forces,
                           const int N_particles,
                           const int grid_size,
                           const float box_size) {

    int gid = get_global_id(0);
    if (gid >= N_particles) return;

    // Pre-compute constants
    const float inv_cell_size = grid_size / box_size;
    const int grid_size2 = grid_size * grid_size;

    // Load position
    float4 pos = positions[gid];

    // Apply periodic boundary conditions
    float x = fmod(pos.x, box_size);
    float y = fmod(pos.y, box_size);
    float z = fmod(pos.z, box_size);

    // Scale to grid coordinates
    float scaled_x = x * inv_cell_size;
    float scaled_y = y * inv_cell_size;
    float scaled_z = z * inv_cell_size;

    int i = (int)floor(scaled_x);
    int j = (int)floor(scaled_y);
    int k = (int)floor(scaled_z);

    // Compute weights
    float dx = scaled_x - i;
    float dy = scaled_y - j;
    float dz = scaled_z - k;

    float wx0 = 1.0f - dx, wx1 = dx;
    float wy0 = 1.0f - dy, wy1 = dy;
    float wz0 = 1.0f - dz, wz1 = dz;

    // Grid indices
    int i1 = (i + 1) % grid_size;
    int j1 = (j + 1) % grid_size;
    int k1 = (k + 1) % grid_size;

    // Vectorized force computation
    float3 force = (float3)(0.0f, 0.0f, 0.0f);

    // Unroll 8 corner interpolations
    float weights[8] = {
        wx0 * wy0 * wz0, wx1 * wy0 * wz0, wx0 * wy1 * wz0, wx0 * wy0 * wz1,
        wx1 * wy1 * wz0, wx1 * wy0 * wz1, wx0 * wy1 * wz1, wx1 * wy1 * wz1
    };

    int indices[8] = {
        i * grid_size2 + j * grid_size + k,
        i1 * grid_size2 + j * grid_size + k,
        i * grid_size2 + j1 * grid_size + k,
        i * grid_size2 + j * grid_size + k1,
        i1 * grid_size2 + j1 * grid_size + k,
        i1 * grid_size2 + j * grid_size + k1,
        i * grid_size2 + j1 * grid_size + k1,
        i1 * grid_size2 + j1 * grid_size + k1
    };

    #pragma unroll 8
    for (int n = 0; n < 8; n++) {
        int idx = indices[n];
        float w = weights[n];
        force.x += grad_x[idx] * w;
        force.y += grad_y[idx] * w;
        force.z += grad_z[idx] * w;
    }

    forces[gid] = (float4)(force.x, force.y, force.z, 0.0f);
}
"""

UPDATE_KERNEL_OPTIMIZED = """
__kernel void update_particles(__global float4* positions,
                             __global float4* velocities,
                             __global const float4* forces,
                             const float dt,
                             const float box_size,
                             const int N_particles) {

    int gid = get_global_id(0);
    if (gid >= N_particles) return;

    // Load current state
    float4 vel = velocities[gid];
    float4 pos = positions[gid];
    float4 force = forces[gid];

    // Leapfrog integration (more stable than Euler)
    vel.x += force.x * dt;
    vel.y += force.y * dt;
    vel.z += force.z * dt;

    pos.x += vel.x * dt;
    pos.y += vel.y * dt;
    pos.z += vel.z * dt;

    // Efficient periodic boundary conditions
    pos.x = pos.x - box_size * floor(pos.x / box_size);
    pos.y = pos.y - box_size * floor(pos.y / box_size);
    pos.z = pos.z - box_size * floor(pos.z / box_size);

    // Store results
    velocities[gid] = vel;
    positions[gid] = pos;
}
"""


class GPUParticleSimulator:
    def __init__(self, N_particles, grid_size, box_size):
        self.N_particles = N_particles
        self.grid_size = grid_size
        self.box_size = box_size

        # Setup OpenCL
        self.ctx, self.queue = setup_opencl_context()

        # Compile optimized kernels
        kernel_source = CIC_KERNEL_OPTIMIZED + FORCE_KERNEL_OPTIMIZED + UPDATE_KERNEL_OPTIMIZED
        program = cl.Program(self.ctx, kernel_source).build(options='-cl-fast-relaxed-math -cl-mad-enable')
        print("Optimized GPU kernels compiled successfully")

        self.cic_kernel = program.cic_density
        self.force_kernel = program.compute_forces
        self.update_kernel = program.update_particles

        # Allocate GPU memory
        mf = cl.mem_flags
        self.positions_gpu = cl.Buffer(self.ctx, mf.READ_WRITE, N_particles * 4 * 4)
        self.velocities_gpu = cl.Buffer(self.ctx, mf.READ_WRITE, N_particles * 4 * 4)
        self.forces_gpu = cl.Buffer(self.ctx, mf.READ_WRITE, N_particles * 4 * 4)
        self.masses_gpu = cl.Buffer(self.ctx, mf.READ_ONLY, N_particles * 4)
        self.density_gpu = cl.Buffer(self.ctx, mf.READ_WRITE, grid_size ** 3 * 4)
        self.grad_x_gpu = cl.Buffer(self.ctx, mf.READ_ONLY, grid_size ** 3 * 4)
        self.grad_y_gpu = cl.Buffer(self.ctx, mf.READ_ONLY, grid_size ** 3 * 4)
        self.grad_z_gpu = cl.Buffer(self.ctx, mf.READ_ONLY, grid_size ** 3 * 4)

        # Optimized work group sizes
        device = self.ctx.devices[0]
        max_wg_size = device.max_work_group_size
        self.local_size = min(max_wg_size, 1024)  # Use maximum work group size
        self.global_size = ((N_particles + self.local_size - 1) // self.local_size) * self.local_size

        print(f"Optimized GPU memory allocated. Work group size: {self.local_size}, Global size: {self.global_size}")

        # Pre-allocate numpy arrays to avoid repeated allocations
        self._temp_density = np.empty((grid_size ** 3,), dtype=np.float32)
        self._temp_positions = np.empty((N_particles, 4), dtype=np.float32)
        self._temp_velocities = np.empty((N_particles, 4), dtype=np.float32)

        # Pre-allocate additional GPU buffers to avoid reallocations
        self._temp_buffer = cl.Buffer(self.ctx, mf.READ_WRITE, max(N_particles * 4 * 4, grid_size ** 3 * 4))

    def upload_data(self, positions, velocities, masses):
        """Upload initial data to GPU"""
        positions_padded = np.column_stack([positions, np.zeros(len(positions))]).astype(np.float32)
        velocities_padded = np.column_stack([velocities, np.zeros(len(velocities))]).astype(np.float32)

        cl.enqueue_copy(self.queue, self.positions_gpu, positions_padded)
        cl.enqueue_copy(self.queue, self.velocities_gpu, velocities_padded)
        cl.enqueue_copy(self.queue, self.masses_gpu, masses.astype(np.float32))
        print("Data uploaded to GPU successfully")

    def compute_density_gpu(self):
        """Compute density on GPU using optimized CIC interpolation"""
        # Clear density array
        cl.enqueue_fill_buffer(self.queue, self.density_gpu, np.float32(0), 0, self.grid_size ** 3 * 4)

        # Launch kernel with local memory
        local_mem_size = 8 * 8 * 8 * 4  # 8x8x8 float cache
        self.cic_kernel(self.queue, (self.global_size,), (self.local_size,),
                        self.positions_gpu, self.masses_gpu, self.density_gpu,
                        np.int32(self.N_particles), np.int32(self.grid_size),
                        np.float32(self.box_size),
                        cl.LocalMemory(local_mem_size))

        return None

    def compute_forces_gpu(self, grad_x, grad_y, grad_z):
        """Compute forces on GPU with minimal data transfer"""
        # Use async copies for better pipelining
        grad_x_flat = grad_x.ravel().astype(np.float32)
        grad_y_flat = grad_y.ravel().astype(np.float32)
        grad_z_flat = grad_z.ravel().astype(np.float32)

        # Async upload
        copy_x = cl.enqueue_copy(self.queue, self.grad_x_gpu, grad_x_flat, is_blocking=False)
        copy_y = cl.enqueue_copy(self.queue, self.grad_y_gpu, grad_y_flat, is_blocking=False)
        copy_z = cl.enqueue_copy(self.queue, self.grad_z_gpu, grad_z_flat, is_blocking=False)

        # Wait for uploads to complete
        cl.wait_for_events([copy_x, copy_y, copy_z])

        # Launch optimized kernel
        self.force_kernel(self.queue, (self.global_size,), (self.local_size,),
                          self.positions_gpu, self.grad_x_gpu, self.grad_y_gpu,
                          self.grad_z_gpu, self.forces_gpu,
                          np.int32(self.N_particles), np.int32(self.grid_size),
                          np.float32(self.box_size))

    def update_particles_gpu(self, dt):
        """Update particle positions and velocities on GPU"""
        self.update_kernel(self.queue, (self.global_size,), (self.local_size,),
                           self.positions_gpu, self.velocities_gpu, self.forces_gpu,
                           np.float32(dt), np.float32(self.box_size), np.int32(self.N_particles))

    def download_positions(self):
        """Download positions from GPU using pre-allocated array"""
        cl.enqueue_copy(self.queue, self._temp_positions, self.positions_gpu)
        return self._temp_positions[:, :3].copy()

    def download_velocities(self):
        """Download velocities from GPU using pre-allocated array"""
        cl.enqueue_copy(self.queue, self._temp_velocities, self.velocities_gpu)
        return self._temp_velocities[:, :3].copy()

    def step_gpu_only(self, dt):
        """Complete simulation step entirely on GPU"""
        # Clear density
        cl.enqueue_fill_buffer(self.queue, self.density_gpu, np.float32(0), 0, self.grid_size ** 3 * 4)

        # Compute density
        local_mem_size = min(8 * 8 * 8 * 4, self.ctx.devices[0].local_mem_size // 2)
        self.cic_kernel(self.queue, (self.global_size,), (self.local_size,),
                        self.positions_gpu, self.masses_gpu, self.density_gpu,
                        np.int32(self.N_particles), np.int32(self.grid_size),
                        np.float32(self.box_size),
                        cl.LocalMemory(local_mem_size))

        # Download density for CPU FFT (unavoidable bottleneck)
        cl.enqueue_copy(self.queue, self._temp_density, self.density_gpu)
        density = self._temp_density.reshape((self.grid_size, self.grid_size, self.grid_size))

        return density


# Optimized FFT with better memory management
def compute_potential_fft_optimized(density, grid_size):
    """Optimized FFT-based potential computation with memory reuse."""
    # Use in-place operations where possible
    density_mean = np.mean(density)
    density -= density_mean  # In-place subtraction

    # Pre-compute k² grid only once (cache it)
    if not hasattr(compute_potential_fft_optimized, '_k2_cache'):
        k = np.fft.fftfreq(grid_size).astype(np.float32)
        kx, ky, kz = np.meshgrid(k, k, k, indexing='ij')
        k2 = kx * kx + ky * ky + kz * kz
        k2[0, 0, 0] = 1.0
        compute_potential_fft_optimized._k2_cache = k2

    k2 = compute_potential_fft_optimized._k2_cache

    # Use scipy's optimized FFT
    density_k = fftn(density, overwrite_x=True)  # In-place FFT
    potential_k = density_k / k2  # In-place division
    potential_k[0, 0, 0] = 0.0

    return np.real(ifftn(potential_k, overwrite_x=True))


def compute_potential_fft_optimized_gpu(density, grid_size):
    """CPU FFT computation"""
    return compute_potential_fft_optimized(density, grid_size)


def compute_kinetic_energy(velocities, masses):
    """Compute total kinetic energy."""
    return 0.5 * np.sum(masses * np.sum(velocities ** 2, axis=1))


def compute_potential_energy(positions, masses, potential, grid_size, box_size):
    """Compute total potential energy."""
    indices = (positions / box_size * grid_size).astype(int) % grid_size
    phi_vals = potential[indices[:, 0], indices[:, 1], indices[:, 2]]
    return 0.5 * np.sum(masses * phi_vals)


def elapsed_time(start_time):
    """Return elapsed time since start_time."""
    return time.time() - start_time


class TrajectoryBuffer:
    """Efficient trajectory storage with optional compression."""

    def __init__(self, max_frames, N_particles, compress=True):
        self.max_frames = max_frames
        self.compress = compress
        self.frames = []
        self.frame_count = 0

    def append(self, positions):
        if self.compress and self.frame_count > 0:
            if self.frame_count % max(1, self.max_frames // 200) == 0:
                self.frames.append(positions.copy().astype(np.float32))
        else:
            self.frames.append(positions.copy().astype(np.float32))
        self.frame_count += 1

    def get_trajectory(self):
        return self.frames


def create_output_directory(path="Outputs"):
    """Create output directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def pyvista_mp4(trajectory, box_size, output_path="Outputs/pm_nbody_sim.mp4",
                fps=20, point_size=2, tracer_size=5):
    """Create MP4 visualization using PyVista."""
    create_output_directory(os.path.dirname(output_path))

    plotter = pv.Plotter(off_screen=True, window_size=(800, 800))
    plotter.set_background("black")

    cloud = pv.PolyData(trajectory[0])
    plotter.add_points(cloud, color="white", point_size=point_size, render_points_as_spheres=False)

    tracer = pv.PolyData(trajectory[0][:1])
    plotter.add_points(tracer, color="red", point_size=tracer_size, render_points_as_spheres=False)

    bounds = pv.Cube(
        center=(box_size / 2, box_size / 2, box_size / 2),
        x_length=box_size, y_length=box_size, z_length=box_size
    )
    plotter.add_mesh(bounds, color='gray', style='wireframe', opacity=0.25, line_width=1)

    temp_frame_path = os.path.join(os.path.dirname(output_path), "_frame_tmp.png")

    with iio.get_writer(output_path, fps=fps) as writer:
        for i, frame in enumerate(trajectory):
            cloud.points = frame
            tracer.points = frame[:1]
            plotter.render()
            plotter.screenshot(temp_frame_path)
            writer.append_data(iio.v2.imread(temp_frame_path))

            if i % 50 == 0:
                print(f"Rendered frame {i}/{len(trajectory)}")

    if os.path.exists(temp_frame_path):
        os.remove(temp_frame_path)
    plotter.close()
    print(f"Video saved to {output_path}")