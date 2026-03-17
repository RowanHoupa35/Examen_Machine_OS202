#!/usr/bin/env python3
"""
ETAPE 2: Numba parallelization (OpenGL).

Objectif:
- utiliser @njit(parallel=True) et prange sur les boucles vraiment independantes
- mesurer le temps calcul vs affichage

Usage:
  NUMBA_NUM_THREADS=1 python3 etape2_numba_parallel.py data/galaxy_1000 0.001 10 10 1 30
  NUMBA_NUM_THREADS=4 python3 etape2_numba_parallel.py data/galaxy_1000 0.001 10 10 1 30
"""

import os
import sys
import time
import numpy as np
import visualizer3d
from numba import njit, prange, get_num_threads

# Constante gravitationnelle en unites [ly^3 / (M_sun * an^2)]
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
    """Version sequentielle volontaire: evite les race conditions sur les comptages de cellules."""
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
    """
    Parallele sur les corps: chaque acceleration a[ibody] est independante.
    """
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


class NumbaStats:
    def __init__(self, max_iterations: int):
        self.max_iterations = max_iterations
        self.iteration = 0
        self.compute_times = []
        self.display_times = []

    def print_periodic(self):
        if self.iteration > 0 and self.iteration % 10 == 0:
            avg_compute = np.mean(self.compute_times[-10:])
            avg_display = np.mean(self.display_times[-10:]) if self.display_times else 0.0
            total = avg_compute + avg_display
            pct_compute = (100.0 * avg_compute / total) if total > 0 else 0.0
            pct_display = (100.0 * avg_display / total) if total > 0 else 0.0
            print(
                f"Iteration {self.iteration:3d}: "
                f"Compute={avg_compute*1000:.2f}ms ({pct_compute:.1f}%) | "
                f"Display={avg_display*1000:.2f}ms ({pct_display:.1f}%)"
            )

    def print_final(self):
        total_compute = float(np.sum(self.compute_times))
        total_display = float(np.sum(self.display_times))
        total_time = total_compute + total_display

        print("\n" + "=" * 60)
        print("ETAPE 2 Resultats (NUMBA PARALLEL)")
        print("=" * 60)
        print(
            f"Temps total de calcul :  {total_compute:.3f}s "
            f"({(100*total_compute/total_time) if total_time>0 else 0.0:.1f}%)"
        )
        print(
            f"Temps total d'affichage :  {total_display:.3f}s "
            f"({(100*total_display/total_time) if total_time>0 else 0.0:.1f}%)"
        )
        ratio = (total_compute / total_display) if total_display > 0 else float("inf")
        print(f"Calcul/ratio d'affichage : {ratio:.2f}x")
        print(f"Total iterations: {self.iteration}")
        if self.compute_times:
            print(f"Avg compute/iter: {np.mean(self.compute_times)*1000:.2f}ms")
        if self.display_times:
            print(f"Avg display/iter: {np.mean(self.display_times)*1000:.2f}ms")
        print("=" * 60)


def run_numba_parallel(filename: str, dt: float, n_cells_per_dir: tuple[int, int, int], max_iterations: int):
    env_threads = os.environ.get("NUMBA_NUM_THREADS", "(unset)")
    print(f"NUMBA_NUM_THREADS env: {env_threads}")

    system = NBodySystem(filename, ncells_per_dir=n_cells_per_dir)

    # Warmup JIT hors mesure pour eviter de polluer les timings.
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
    print(f"Numba runtime threads (detected): {get_num_threads()}")

    stats = NumbaStats(max_iterations=max_iterations)

    intensity = np.clip(system.masses / system.max_mass, 0.5, 1.0)
    bounds = [
        [system.box[0][0], system.box[1][0]],
        [system.box[0][1], system.box[1][1]],
        [system.box[0][2], system.box[1][2]],
    ]

    visualizer = visualizer3d.Visualizer3D(system.positions, system.colors, intensity, bounds)

    original_render = visualizer._render

    def timed_render():
        t0 = time.perf_counter()
        original_render()
        t1 = time.perf_counter()
        stats.display_times.append(t1 - t0)

    visualizer._render = timed_render

    def updater(local_dt: float):
        t0 = time.perf_counter()
        system.step_verlet(local_dt)
        t1 = time.perf_counter()
        stats.compute_times.append(t1 - t0)

        stats.iteration += 1
        stats.print_periodic()

        if stats.iteration >= stats.max_iterations:
            visualizer.running = False

        return system.positions

    print(
        f"Simulation de {filename} avec dt={dt}, grille={n_cells_per_dir}, "
        f"max_iterations={max_iterations}"
    )
    visualizer.run(updater=updater, dt=dt)
    stats.print_final()


def main():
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

    run_numba_parallel(filename, dt, n_cells_per_dir, max_iterations)


if __name__ == "__main__":
    main()
