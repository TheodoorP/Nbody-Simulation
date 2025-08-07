from functions import *
import numpy as np
import matplotlib.pyplot as plt
import logging as log

# Simulation parameters
N_particles = 5000
tracer_mass = 5
grid_size = 256
box_size = 40.0
dt = 0.01
steps = 500

# Configure logging
log_level = 'INFO'
log.basicConfig(level=getattr(log, log_level), format='[%(levelname)s] %(message)s')
log.getLogger('matplotlib').setLevel(log.ERROR)

# Pre-compute constants
cell_size = box_size / grid_size
inv_dt = 1.0 / dt
log_interval = 100
energy_interval = 10

# Track time
start_time = time.time()

# Initialize particle data
centre = box_size / 2
spread = box_size / 16
positions = np.random.normal(loc=centre, scale=spread, size=(N_particles, 3)).astype(np.float32)
velocities = np.zeros((N_particles, 3), dtype=np.float32)
masses = np.ones(N_particles, dtype=np.float32)
masses[0] = tracer_mass

# Initialize GPU simulator
print("Initializing GPU simulator...")
gpu_sim = GPUParticleSimulator(N_particles, grid_size, box_size)
gpu_sim.upload_data(positions, velocities, masses)

# Pre-allocate arrays
trajectory_buffer = TrajectoryBuffer(steps, N_particles, compress=True)
energies = []
trajectory_buffer.append(positions.copy())

print(f"GPU initialization completed. Starting main loop with {N_particles} particles...")

# GPU-accelerated main loop with minimal transfers
for step in range(steps):
    if step % log_interval == 0:
        log.info(f"Step {step}/{steps}: Computing trajectories on GPU...")

    # Complete GPU step with minimal CPU interaction
    density = gpu_sim.step_gpu_only(dt)

    # CPU-only FFT and gradients (temporary bottleneck)
    potential = compute_potential_fft_optimized_gpu(density, grid_size)
    grad_x = np.gradient(potential, axis=0)
    grad_y = np.gradient(potential, axis=1)
    grad_z = np.gradient(potential, axis=2)

    # Continue on GPU
    gpu_sim.compute_forces_gpu(grad_x, grad_y, grad_z)
    gpu_sim.update_particles_gpu(dt)

    # Minimize downloads
    if step % max(1, steps // 50) == 0 or step == 0:  # Fewer trajectory saves
        positions = gpu_sim.download_positions()
        trajectory_buffer.append(positions)

    if step % (energy_interval * 5) == 0:  # Less frequent energy computation
        positions = gpu_sim.download_positions()
        velocities = gpu_sim.download_velocities()
        KE = compute_kinetic_energy(velocities, masses)
        PE = compute_potential_energy(positions, masses, potential, grid_size, box_size)
        energies.append([KE, PE, KE + PE])

print(f"GPU main loop completed in {elapsed_time(start_time):.2f} seconds.")

# Download final results
final_positions = gpu_sim.download_positions()
final_velocities = gpu_sim.download_velocities()

# Energy plotting
energies = np.array(energies)
plt.figure(figsize=(10, 6))
steps_energy = np.arange(0, len(energies) * energy_interval, energy_interval)
plt.plot(steps_energy, energies[:, 0], label='Kinetic', linewidth=2)
plt.plot(steps_energy, energies[:, 1], label='Potential', linewidth=2)
plt.plot(steps_energy, energies[:, 2], label='Total', linewidth=2)
plt.xlabel('Step')
plt.ylabel('Energy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Visualization
print("Initializing visualization...")
trajectory = trajectory_buffer.get_trajectory()
pyvista_mp4(trajectory, box_size)

print('GPU simulation and visualization complete!')
print(f"Total simulation time: {elapsed_time(start_time):.2f} seconds.")