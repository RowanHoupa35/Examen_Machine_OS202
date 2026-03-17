#!/usr/bin/env python3
"""
ETAPE 3: separation MPI entre affichage et calcul.

Architecture:
- rang 0: affichage OpenGL/SDL2
- rang 1: calcul des trajectoires avec Numba

Usage:
  NUMBA_NUM_THREADS=4 mpirun -np 2 \
    "/home/rhoupa/ENSTA 206/.venv/bin/python" etape3_mpi_split.py \
    data/galaxy_1000 0.001 10 10 1 30
"""

import os
import sys
import time
import numpy as np
import visualizer3d
from mpi4py import MPI
from numba import njit, prange, get_num_threads

G = 1.560339e-13


@njit
def update_stars_in_grid(
    cell_start_indices: np.ndarray,
    body_indices: np.ndarray,
    cell_masses: np.ndarray,
    cell_com_positions: np.ndarray,
    masses: np.ndarray,
    positions: np.ndarray,
    grid_min: np.ndarray,
    grid_max: np.ndarray,
    cell_size: np.ndarray,
    n_cells: np.ndarray,
):
    n_bodies = positions.shape[0]

    cell_start_indices.fill(-1)
    cell_counts = np.zeros(shape=(np.prod(n_cells),), dtype=np.int64)

    for ibody in range(n_bodies):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1]
        cell_counts[morse_idx] += 1

    running_index = 0
    for i in range(len(cell_counts)):
        cell_start_indices[i] = running_index
        running_index += cell_counts[i]
    cell_start_indices[len(cell_counts)] = running_index

    current_counts = np.zeros(shape=(np.prod(n_cells),), dtype=np.int64)
    for ibody in range(n_bodies):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1]
        index_in_cell = cell_start_indices[morse_idx] + current_counts[morse_idx]
        body_indices[index_in_cell] = ibody
        current_counts[morse_idx] += 1

    for i in range(len(cell_counts)):
        cell_mass = 0.0
        com_position = np.zeros(3, dtype=np.float32)
        start_idx = cell_start_indices[i]
        end_idx = cell_start_indices[i + 1]

        for j in range(start_idx, end_idx):
            ibody = body_indices[j]
            m = masses[ibody]
            cell_mass += m
            com_position += positions[ibody] * m

        if cell_mass > 0.0:
            com_position /= cell_mass

        cell_masses[i] = cell_mass
        cell_com_positions[i] = com_position


@njit(parallel=True)
def compute_acceleration(
    positions: np.ndarray,
    masses: np.ndarray,
    cell_start_indices: np.ndarray,
    body_indices: np.ndarray,
    cell_masses: np.ndarray,
    cell_com_positions: np.ndarray,
    grid_min: np.ndarray,
    grid_max: np.ndarray,
    cell_size: np.ndarray,
    n_cells: np.ndarray,
):
    n_bodies = positions.shape[0]
    a = np.zeros_like(positions)

    for ibody in prange(n_bodies):
        pos = positions[ibody]
        cell_idx = np.floor((pos - grid_min) / cell_size).astype(np.int64)

        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0

        for ix in range(n_cells[0]):
            for iy in range(n_cells[1]):
                for iz in range(n_cells[2]):
                    morse_idx = ix + iy * n_cells[0] + iz * n_cells[0] * n_cells[1]

                    if (
                        abs(ix - cell_idx[0]) > 2
                        or abs(iy - cell_idx[1]) > 2
                        or abs(iz - cell_idx[2]) > 2
                    ):
                        cell_com = cell_com_positions[morse_idx]
                        cell_mass = cell_masses[morse_idx]
                        if cell_mass > 0.0:
                            direction = cell_com - pos
                            distance = np.sqrt(
                                direction[0] * direction[0]
                                + direction[1] * direction[1]
                                + direction[2] * direction[2]
                            )
                            if distance > 1.0e-10:
                                inv_dist3 = 1.0 / (distance * distance * distance)
                                a[ibody, :] += G * direction[:] * inv_dist3 * cell_mass
                    else:
                        start_idx = cell_start_indices[morse_idx]
                        end_idx = cell_start_indices[morse_idx + 1]
                        for j in range(start_idx, end_idx):
                            jbody = body_indices[j]
                            if jbody != ibody:
                                direction = positions[jbody] - pos
                                distance = np.sqrt(
                                    direction[0] * direction[0]
                                    + direction[1] * direction[1]
                                    + direction[2] * direction[2]
                                )
                                if distance > 1.0e-10:
                                    inv_dist3 = 1.0 / (distance * distance * distance)
                                    a[ibody, :] += G * direction[:] * inv_dist3 * masses[jbody]
    return a


class SpatialGrid:
    def __init__(self, positions: np.ndarray, nb_cells_per_dim: tuple[int, int, int]):
        self.min_bounds = np.min(positions, axis=0) - 1.0e-6
        self.max_bounds = np.max(positions, axis=0) + 1.0e-6
        self.n_cells = np.array(nb_cells_per_dim)
        self.cell_size = (self.max_bounds - self.min_bounds) / self.n_cells
        self.cell_start_indices = np.full(np.prod(self.n_cells) + 1, -1, dtype=np.int64)
        self.body_indices = np.empty(shape=(positions.shape[0],), dtype=np.int64)
        self.cell_masses = np.zeros(shape=(np.prod(self.n_cells),), dtype=np.float32)
        self.cell_com_positions = np.zeros(shape=(np.prod(self.n_cells), 3), dtype=np.float32)

    def update(self, positions: np.ndarray, masses: np.ndarray):
        update_stars_in_grid(
            self.cell_start_indices,
            self.body_indices,
            self.cell_masses,
            self.cell_com_positions,
            masses,
            positions,
            self.min_bounds,
            self.max_bounds,
            self.cell_size,
            self.n_cells,
        )


def generate_star_color(mass: float) -> tuple[int, int, int]:
    if mass > 5.0:
        return (150, 180, 255)
    if mass > 2.0:
        return (255, 255, 255)
    if mass >= 1.0:
        return (255, 255, 200)
    return (255, 150, 100)


class NBodySystem:
    def __init__(self, filename: str, ncells_per_dir: tuple[int, int, int]):
        positions = []
        velocities = []
        masses = []

        self.max_mass = 0.0
        self.box = np.array([[-1.0e-6, -1.0e-6, -1.0e-6], [1.0e-6, 1.0e-6, 1.0e-6]], dtype=np.float64)

        with open(filename, "r", encoding="utf-8") as fich:
            line = fich.readline()
            while line:
                data = line.split()
                masses.append(float(data[0]))
                positions.append([float(data[1]), float(data[2]), float(data[3])])
                velocities.append([float(data[4]), float(data[5]), float(data[6])])
                self.max_mass = max(self.max_mass, masses[-1])

                for i in range(3):
                    self.box[0][i] = min(self.box[0][i], positions[-1][i] - 1.0e-6)
                    self.box[1][i] = max(self.box[1][i], positions[-1][i] + 1.0e-6)

                line = fich.readline()

        self.positions = np.array(positions, dtype=np.float32)
        self.velocities = np.array(velocities, dtype=np.float32)
        self.masses = np.array(masses, dtype=np.float32)
        self.colors = np.array([generate_star_color(m) for m in masses], dtype=np.float32)
        self.grid = SpatialGrid(self.positions, ncells_per_dir)
        self.grid.update(self.positions, self.masses)

    def step_verlet(self, dt: float):
        a = compute_acceleration(
            self.positions,
            self.masses,
            self.grid.cell_start_indices,
            self.grid.body_indices,
            self.grid.cell_masses,
            self.grid.cell_com_positions,
            self.grid.min_bounds,
            self.grid.max_bounds,
            self.grid.cell_size,
            self.grid.n_cells,
        )
        self.positions += self.velocities * dt + 0.5 * a * dt * dt
        self.grid.update(self.positions, self.masses)
        a_new = compute_acceleration(
            self.positions,
            self.masses,
            self.grid.cell_start_indices,
            self.grid.body_indices,
            self.grid.cell_masses,
            self.grid.cell_com_positions,
            self.grid.min_bounds,
            self.grid.max_bounds,
            self.grid.cell_size,
            self.grid.n_cells,
        )
        self.velocities += 0.5 * (a + a_new) * dt


class DisplayStats:
    def __init__(self):
        self.display_times = []

    def add(self, value: float):
        self.display_times.append(value)

    def print_final(self):
        total_display = float(np.sum(self.display_times))
        avg_display = float(np.mean(self.display_times)) if self.display_times else 0.0
        print("\n" + "=" * 60)
        print("[P0] DISPLAY RESULTS")
        print("=" * 60)
        print(f"Total display time: {total_display:.3f}s")
        print(f"Avg display/iter: {avg_display*1000:.2f}ms")
        print("=" * 60)


class ComputeStats:
    def __init__(self):
        self.compute_times = []
        self.mpi_times = []

    def add(self, compute_time: float, mpi_time: float):
        self.compute_times.append(compute_time)
        self.mpi_times.append(mpi_time)

    def print_final(self):
        total_compute = float(np.sum(self.compute_times))
        total_mpi = float(np.sum(self.mpi_times))
        avg_compute = float(np.mean(self.compute_times)) if self.compute_times else 0.0
        avg_mpi = float(np.mean(self.mpi_times)) if self.mpi_times else 0.0
        total = total_compute + total_mpi

        print("\n" + "=" * 60)
        print("[P1] Résultats du calcul")
        print("=" * 60)
        print(f"Temps total de calcul : {total_compute:.3f}s")
        print(f"Temps total MPI :     {total_mpi:.3f}s")
        print(f"Calcul moyen/itération :   {avg_compute*1000:.2f}ms")
        print(f"MPI moyen/itération :       {avg_mpi*1000:.2f}ms")
        print(f"Surcharge MPI :       {(100*total_mpi/total) if total>0 else 0.0:.1f}%")
        print("=" * 60)


def parse_args():
    filename = "data/galaxy_1000"
    dt = 0.001
    n_cells_per_dir = (20, 20, 1)
    max_iterations = 50

    if len(sys.argv) > 1:
        filename = sys.argv[1]
    if len(sys.argv) > 2:
        dt = float(sys.argv[2])
    if len(sys.argv) > 5:
        n_cells_per_dir = (int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    if len(sys.argv) > 6:
        max_iterations = int(sys.argv[6])

    return filename, dt, n_cells_per_dir, max_iterations


def run_display(comm, filename: str, max_iterations: int):
    system = NBodySystem(filename, (1, 1, 1))
    stats = DisplayStats()

    intensity = np.clip(system.masses / system.max_mass, 0.5, 1.0)
    bounds = [
        [system.box[0][0], system.box[1][0]],
        [system.box[0][1], system.box[1][1]],
        [system.box[0][2], system.box[1][2]],
    ]

    visualizer = visualizer3d.Visualizer3D(system.positions, system.colors, intensity, bounds)
    positions_buffer = np.empty_like(system.positions)

    print(f"[P0] Display process ready for {max_iterations} frames")
    print("[P0] Waiting for updated positions from P1...")
    sys.stdout.flush()

    running = True
    iteration = 0
    while running and iteration < max_iterations:
        comm.Recv(positions_buffer, source=1, tag=0)

        t0 = time.perf_counter()
        visualizer.update_points(positions_buffer)
        running = visualizer._handle_events()
        visualizer._render()
        t1 = time.perf_counter()
        stats.add(t1 - t0)

        continue_flag = np.array([1 if running and (iteration + 1 < max_iterations) else 0], dtype=np.int32)
        comm.Send(continue_flag, dest=1, tag=1)

        iteration += 1
        if iteration % 10 == 0:
            avg = np.mean(stats.display_times[-10:])
            print(f"[P0] Iteration {iteration:3d}: display={avg*1000:.2f}ms")
            sys.stdout.flush()

    visualizer.cleanup()
    stats.print_final()


def run_compute(comm, filename: str, dt: float, n_cells_per_dir: tuple[int, int, int], max_iterations: int):
    env_threads = os.environ.get("NUMBA_NUM_THREADS", "(unset)")
    print(f"[P1] NUMBA_NUM_THREADS env: {env_threads}")

    system = NBodySystem(filename, n_cells_per_dir)

    _ = compute_acceleration(
        system.positions,
        system.masses,
        system.grid.cell_start_indices,
        system.grid.body_indices,
        system.grid.cell_masses,
        system.grid.cell_com_positions,
        system.grid.min_bounds,
        system.grid.max_bounds,
        system.grid.cell_size,
        system.grid.n_cells,
    )
    print(f"[P1] Numba runtime threads (detected): {get_num_threads()}")
    print(f"[P1] Compute process ready for at most {max_iterations} iterations")
    sys.stdout.flush()

    stats = ComputeStats()
    continue_flag = np.array([1], dtype=np.int32)

    for iteration in range(max_iterations):
        t0 = time.perf_counter()
        system.step_verlet(dt)
        t1 = time.perf_counter()

        t2 = time.perf_counter()
        comm.Send(system.positions.copy(), dest=0, tag=0)
        comm.Recv(continue_flag, source=0, tag=1)
        t3 = time.perf_counter()

        stats.add(t1 - t0, t3 - t2)

        if (iteration + 1) % 10 == 0:
            avg_compute = np.mean(stats.compute_times[-10:])
            avg_mpi = np.mean(stats.mpi_times[-10:])
            print(f"[P1] Iteration {iteration+1:3d}: compute={avg_compute*1000:.2f}ms, mpi={avg_mpi*1000:.2f}ms")
            sys.stdout.flush()

        if continue_flag[0] == 0:
            break

    stats.print_final()


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size != 2:
        if rank == 0:
            print(f"ERROR: etape3_mpi_split.py requires exactly 2 MPI processes, got {size}")
        comm.Abort(1)

    filename, dt, n_cells_per_dir, max_iterations = parse_args()

    if rank == 0:
        run_display(comm, filename, max_iterations)
    else:
        run_compute(comm, filename, dt, n_cells_per_dir, max_iterations)

    if rank == 0:
        print("\n[All] Step 3 completed successfully")


if __name__ == "__main__":
    main()
