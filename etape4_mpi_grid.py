#!/usr/bin/env python3
"""
ETAPE 4: MPI grid + cellules fantomes.

Strategie implementee:
- decomposition 2D de la grille globale entre processus MPI
- chaque processus possede les corps dans ses cellules locales
- a chaque iteration:
  1. aggregation globale des corps possedes (communication)
  2. extraction des corps locaux + corps fantomes (cellules voisines)
  3. construction des masses/centres de masse de toutes les cellules via Allreduce
  4. calcul des accelerations uniquement pour les corps locaux
  5. transfert implicite de propriete au pas suivant via repartition par cellules

Ce n'est pas l'implementation la plus efficace possible, mais elle est correcte,
mesurable, et permet d'etudier le cout communication/calcul ainsi que le load imbalance.

Usage:
  NUMBA_NUM_THREADS=2 mpirun -np 4 \
    "/home/rhoupa/ENSTA 206/.venv/bin/python" etape4_mpi_grid.py \
    data/galaxy_1000 0.001 15 15 1 10
"""

import os
import sys
import time
import numpy as np
from mpi4py import MPI
from numba import njit, prange, get_num_threads

G = 1.560339e-13


@njit
def build_indexed_grid(
    positions: np.ndarray,
    masses: np.ndarray,
    grid_min: np.ndarray,
    cell_size: np.ndarray,
    n_cells: np.ndarray,
):
    n_bodies = positions.shape[0]
    n_total_cells = np.prod(n_cells)

    cell_start_indices = np.full(n_total_cells + 1, -1, dtype=np.int64)
    body_indices = np.empty(n_bodies, dtype=np.int64)
    cell_counts = np.zeros(n_total_cells, dtype=np.int64)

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
    for i in range(n_total_cells):
        cell_start_indices[i] = running_index
        running_index += cell_counts[i]
    cell_start_indices[n_total_cells] = running_index

    current_counts = np.zeros(n_total_cells, dtype=np.int64)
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

    return cell_start_indices, body_indices


@njit
def compute_local_cell_contributions(
    positions: np.ndarray,
    masses: np.ndarray,
    grid_min: np.ndarray,
    cell_size: np.ndarray,
    n_cells: np.ndarray,
):
    n_total_cells = np.prod(n_cells)
    cell_masses = np.zeros(n_total_cells, dtype=np.float64)
    cell_weighted_positions = np.zeros((n_total_cells, 3), dtype=np.float64)

    for ibody in range(positions.shape[0]):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1]
        mass = masses[ibody]
        cell_masses[morse_idx] += mass
        cell_weighted_positions[morse_idx, :] += mass * positions[ibody, :]

    return cell_masses, cell_weighted_positions


@njit(parallel=True)
def compute_acceleration_local(
    target_positions: np.ndarray,
    near_positions: np.ndarray,
    near_masses: np.ndarray,
    near_cell_start_indices: np.ndarray,
    near_body_indices: np.ndarray,
    global_cell_masses: np.ndarray,
    global_cell_com_positions: np.ndarray,
    grid_min: np.ndarray,
    cell_size: np.ndarray,
    n_cells: np.ndarray,
):
    n_bodies = target_positions.shape[0]
    a = np.zeros((n_bodies, 3), dtype=np.float32)

    for ibody in prange(n_bodies):
        pos = target_positions[ibody]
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
                        abs(ix - cell_idx[0]) > 1
                        or abs(iy - cell_idx[1]) > 1
                        or abs(iz - cell_idx[2]) > 1
                    ):
                        cell_mass = global_cell_masses[morse_idx]
                        if cell_mass > 0.0:
                            direction = global_cell_com_positions[morse_idx] - pos
                            distance = np.sqrt(
                                direction[0] * direction[0]
                                + direction[1] * direction[1]
                                + direction[2] * direction[2]
                            )
                            if distance > 1.0e-10:
                                inv_dist3 = 1.0 / (distance * distance * distance)
                                a[ibody, :] += G * direction[:] * inv_dist3 * cell_mass
                    else:
                        start_idx = near_cell_start_indices[morse_idx]
                        end_idx = near_cell_start_indices[morse_idx + 1]
                        for j in range(start_idx, end_idx):
                            jbody = near_body_indices[j]
                            direction = near_positions[jbody] - pos
                            distance = np.sqrt(
                                direction[0] * direction[0]
                                + direction[1] * direction[1]
                                + direction[2] * direction[2]
                            )
                            if distance > 1.0e-10:
                                inv_dist3 = 1.0 / (distance * distance * distance)
                                a[ibody, :] += G * direction[:] * inv_dist3 * near_masses[jbody]
    return a


@njit
def cell_ids_for_positions(
    positions: np.ndarray,
    grid_min: np.ndarray,
    cell_size: np.ndarray,
    n_cells: np.ndarray,
):
    cell_ids = np.empty((positions.shape[0], 3), dtype=np.int64)
    for ibody in range(positions.shape[0]):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        cell_ids[ibody, :] = cell_idx
    return cell_ids


def load_system(filename: str):
    positions = []
    velocities = []
    masses = []

    with open(filename, "r", encoding="utf-8") as fich:
        for line in fich:
            data = line.split()
            masses.append(float(data[0]))
            positions.append([float(data[1]), float(data[2]), float(data[3])])
            velocities.append([float(data[4]), float(data[5]), float(data[6])])

    return (
        np.array(positions, dtype=np.float32),
        np.array(velocities, dtype=np.float32),
        np.array(masses, dtype=np.float32),
    )


def split_bounds(n_cells: int, n_parts: int, coord: int):
    start = (n_cells * coord) // n_parts
    end = (n_cells * (coord + 1)) // n_parts
    return start, end


def gather_global_arrays(comm, positions, velocities, masses):
    chunks = comm.allgather((positions, velocities, masses))
    all_positions = np.vstack([chunk[0] for chunk in chunks if chunk[0].shape[0] > 0])
    all_velocities = np.vstack([chunk[1] for chunk in chunks if chunk[1].shape[0] > 0])
    all_masses = np.concatenate([chunk[2] for chunk in chunks if chunk[2].shape[0] > 0])
    return all_positions.astype(np.float32), all_velocities.astype(np.float32), all_masses.astype(np.float32)


def gather_global_positions_and_masses(comm, positions, masses):
    chunks = comm.allgather((positions, masses))
    all_positions = np.vstack([chunk[0] for chunk in chunks if chunk[0].shape[0] > 0])
    all_masses = np.concatenate([chunk[1] for chunk in chunks if chunk[1].shape[0] > 0])
    return all_positions.astype(np.float32), all_masses.astype(np.float32)


def ownership_masks(cell_ids, x_start, x_end, y_start, y_end):
    owned = (
        (cell_ids[:, 0] >= x_start)
        & (cell_ids[:, 0] < x_end)
        & (cell_ids[:, 1] >= y_start)
        & (cell_ids[:, 1] < y_end)
    )

    ghost = (
        (cell_ids[:, 0] >= max(0, x_start - 1))
        & (cell_ids[:, 0] < x_end + 1)
        & (cell_ids[:, 1] >= max(0, y_start - 1))
        & (cell_ids[:, 1] < y_end + 1)
    )

    return owned, ghost


def compute_global_cell_com(local_positions, local_masses, grid_min, cell_size, n_cells, comm):
    local_cell_masses, local_weighted = compute_local_cell_contributions(
        local_positions, local_masses, grid_min, cell_size, n_cells
    )
    global_cell_masses = np.empty_like(local_cell_masses)
    global_weighted = np.empty_like(local_weighted)
    comm.Allreduce(local_cell_masses, global_cell_masses, op=MPI.SUM)
    comm.Allreduce(local_weighted, global_weighted, op=MPI.SUM)

    global_cell_com_positions = np.zeros_like(global_weighted)
    nonzero = global_cell_masses > 0.0
    global_cell_com_positions[nonzero] = (
        global_weighted[nonzero] / global_cell_masses[nonzero, np.newaxis]
    )
    return global_cell_masses.astype(np.float32), global_cell_com_positions.astype(np.float32)


def parse_args():
    filename = "data/galaxy_1000"
    dt = 0.001
    n_cells_per_dir = (15, 15, 1)
    max_iterations = 20

    if len(sys.argv) > 1:
        filename = sys.argv[1]
    if len(sys.argv) > 2:
        dt = float(sys.argv[2])
    if len(sys.argv) > 5:
        n_cells_per_dir = (int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    if len(sys.argv) > 6:
        max_iterations = int(sys.argv[6])
    return filename, dt, n_cells_per_dir, max_iterations


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    side = int(np.sqrt(size))
    if side * side != size:
        if rank == 0:
            print(f"ERROR: etape4_mpi_grid.py requires a perfect square number of processes, got {size}")
        comm.Abort(1)

    filename, dt, n_cells_per_dir, max_iterations = parse_args()
    n_cells = np.array(n_cells_per_dir, dtype=np.int64)

    coords = (rank // side, rank % side)
    x_start, x_end = split_bounds(n_cells[0], side, coords[0])
    y_start, y_end = split_bounds(n_cells[1], side, coords[1])

    all_positions0, all_velocities0, all_masses0 = load_system(filename)
    grid_min = np.min(all_positions0, axis=0) - 1.0e-6
    grid_max = np.max(all_positions0, axis=0) + 1.0e-6
    cell_size = (grid_max - grid_min) / n_cells

    cell_ids0 = cell_ids_for_positions(all_positions0, grid_min, cell_size, n_cells)
    owned0, _ = ownership_masks(cell_ids0, x_start, x_end, y_start, y_end)

    positions = all_positions0[owned0].copy()
    velocities = all_velocities0[owned0].copy()
    masses = all_masses0[owned0].copy()

    if rank == 0:
        print("\n ETAPE 4: MPI GRID + GHOST CELLS ")
        print(f"Processus: {size} ({side}x{side})")
        print(f"NUMBA_NUM_THREADS env: {os.environ.get('NUMBA_NUM_THREADS', '(unset)')}")
        print(f"Input: {filename}, dt={dt}, grid={tuple(n_cells_per_dir)}, max_iterations={max_iterations}")
        print("=" * 60)
    print(f"[P{rank}] coords={coords} local_cells=x[{x_start},{x_end}) y[{y_start},{y_end}) owned_bodies={len(positions)}")
    sys.stdout.flush()

    # Warmup JIT.
    global_cell_masses, global_cell_com_positions = compute_global_cell_com(
        positions, masses, grid_min, cell_size, n_cells, comm
    )
    _, near_mask0 = ownership_masks(cell_ids0, x_start, x_end, y_start, y_end)
    near_positions0 = all_positions0[near_mask0].copy()
    near_masses0 = all_masses0[near_mask0].copy()
    near_start0, near_indices0 = build_indexed_grid(near_positions0, near_masses0, grid_min, cell_size, n_cells)
    _ = compute_acceleration_local(
        positions,
        near_positions0,
        near_masses0,
        near_start0,
        near_indices0,
        global_cell_masses,
        global_cell_com_positions,
        grid_min,
        cell_size,
        n_cells,
    )
    if rank == 0:
        print(f"Numba runtime threads (detected): {get_num_threads()}")

    compute_times = []
    exchange_times = []
    local_body_counts = []

    for iteration in range(max_iterations):
        t_exchange0 = time.perf_counter()

        all_positions, all_velocities, all_masses = gather_global_arrays(comm, positions, velocities, masses)
        cell_ids = cell_ids_for_positions(all_positions, grid_min, cell_size, n_cells)
        owned_mask, near_mask = ownership_masks(cell_ids, x_start, x_end, y_start, y_end)

        local_positions = all_positions[owned_mask].copy()
        local_velocities = all_velocities[owned_mask].copy()
        local_masses = all_masses[owned_mask].copy()

        near_positions = all_positions[near_mask].copy()
        near_masses = all_masses[near_mask].copy()

        global_cell_masses, global_cell_com_positions = compute_global_cell_com(
            local_positions, local_masses, grid_min, cell_size, n_cells, comm
        )
        near_cell_start, near_body_indices = build_indexed_grid(
            near_positions, near_masses, grid_min, cell_size, n_cells
        )

        t_exchange1 = time.perf_counter()
        exchange_times.append(t_exchange1 - t_exchange0)
        local_body_counts.append(len(local_positions))

        t_compute0 = time.perf_counter()
        accel = compute_acceleration_local(
            local_positions,
            near_positions,
            near_masses,
            near_cell_start,
            near_body_indices,
            global_cell_masses,
            global_cell_com_positions,
            grid_min,
            cell_size,
            n_cells,
        )

        positions_new = local_positions + local_velocities * dt + 0.5 * accel * dt * dt

        # Synchronise les positions mises a jour de tous les processus avant a_new.
        all_positions_after, all_masses_after = gather_global_positions_and_masses(
            comm, positions_new, local_masses
        )
        cell_ids_after = cell_ids_for_positions(all_positions_after, grid_min, cell_size, n_cells)
        _, near_mask_after = ownership_masks(cell_ids_after, x_start, x_end, y_start, y_end)
        near_positions_after = all_positions_after[near_mask_after].copy()
        near_masses_after = all_masses_after[near_mask_after].copy()
        near_cell_start_after, near_body_indices_after = build_indexed_grid(
            near_positions_after, near_masses_after, grid_min, cell_size, n_cells
        )

        local_cell_masses_after, local_cell_com_positions_after = compute_global_cell_com(
            positions_new, local_masses, grid_min, cell_size, n_cells, comm
        )
        accel_new = compute_acceleration_local(
            positions_new,
            near_positions_after,
            near_masses_after,
            near_cell_start_after,
            near_body_indices_after,
            local_cell_masses_after,
            local_cell_com_positions_after,
            grid_min,
            cell_size,
            n_cells,
        )

        velocities_new = local_velocities + 0.5 * (accel + accel_new) * dt

        positions = positions_new
        velocities = velocities_new
        masses = local_masses

        t_compute1 = time.perf_counter()
        compute_times.append(t_compute1 - t_compute0)

        if (iteration + 1) % 5 == 0:
            avg_compute = np.mean(compute_times[-5:])
            avg_exchange = np.mean(exchange_times[-5:])
            print(
                f"[P{rank}] Iter {iteration+1:3d}: local_bodies={len(positions):4d}, "
                f"compute={avg_compute*1000:.2f}ms, exchange={avg_exchange*1000:.2f}ms"
            )
            sys.stdout.flush()

    total_compute = float(np.sum(compute_times))
    total_exchange = float(np.sum(exchange_times))
    max_compute = comm.allreduce(total_compute, op=MPI.MAX)
    min_compute = comm.allreduce(total_compute, op=MPI.MIN)
    max_exchange = comm.allreduce(total_exchange, op=MPI.MAX)
    avg_compute = comm.allreduce(total_compute, op=MPI.SUM) / size
    avg_exchange = comm.allreduce(total_exchange, op=MPI.SUM) / size
    max_bodies = comm.allreduce(max(local_body_counts) if local_body_counts else 0, op=MPI.MAX)
    min_bodies = comm.allreduce(min(local_body_counts) if local_body_counts else 0, op=MPI.MIN)

    if rank == 0:
        print("\n" + "=" * 60)
        print("ETAPE 4 Resultats (MPI GRID + GHOST CELLS)")
        print("=" * 60)
        print(f"Avg compute per rank: {avg_compute:.3f}s")
        print(f"Max compute rank:     {max_compute:.3f}s")
        print(f"Min compute rank:     {min_compute:.3f}s")
        print(f"Avg exchange per rank:{avg_exchange:.3f}s")
        print(f"Max exchange rank:    {max_exchange:.3f}s")
        print(f"Local body count min/max across run: {min_bodies} / {max_bodies}")
        if avg_compute > 0:
            print(f"Compute imbalance factor (max/avg): {max_compute/avg_compute:.2f}x")
        if avg_exchange > 0:
            print(f"Exchange/computation ratio: {avg_exchange/avg_compute:.2f}")
        print("=" * 60)
        print("Interpretation:")
        print("- si max/avg est grand, la densite radiale cree un desequilibre de charge")
        print("- si exchange devient comparable au compute, la communication limite l'acceleration")


if __name__ == "__main__":
    main()
