#include "Heat.hpp"

#include <deal.II/distributed/solution_transfer.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>

void HeatQuad::create_mesh() {
    mesh = std::make_unique<parallel::distributed::Triangulation<dim>>(MPI_COMM_WORLD);

    // Every process reads the whole coarse mesh; p4est then distributes its refinements.
    GridIn<dim> grid_in;
    grid_in.attach_triangulation(*mesh);

    std::ifstream mesh_file(mesh_file_name);
    grid_in.read_msh(mesh_file);
}

void HeatQuad::create_fe() {
    fe = std::make_unique<FE_Q<dim>>(r);
    quadrature = std::make_unique<QGauss<dim>>(r + 1);
    face_quadrature = std::make_unique<QGauss<dim - 1>>(r + 1);
    mapping = std::make_unique<MappingQ<dim>>(1);
}

bool HeatQuad::remesh(const Vector<double> &indicators, const double &lower, const double &upper, bool allow_refine,
                      bool allow_coarsen) {
    const types::global_cell_index n_cells_before = mesh->n_global_active_cells();
    const bool can_refine = (dof_handler->n_dofs() < max_dofs);

    // Equidistribution: each cell should carry 1/N of the bounds on the total estimate.
    const double n_cells = static_cast<double>(n_cells_before);
    for (const auto &cell : mesh->active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }
        const double indicator = indicators[cell->active_cell_index()];
        if (allow_refine && can_refine && indicator > upper / n_cells &&
            cell->level() < static_cast<int>(max_level)) {
            cell->set_refine_flag();
        } else if (allow_coarsen && indicator < lower / n_cells && cell->level() > static_cast<int>(min_level)) {
            cell->set_coarsen_flag();
        }
    }

    // Drops the coarsen flags that cannot be applied (level 0 cells, incomplete families).
    mesh->prepare_coarsening_and_refinement();
    unsigned int n_flagged = 0;
    for (const auto &cell : mesh->active_cell_iterators()) {
        if (cell->is_locally_owned() && (cell->refine_flag_set() || cell->coarsen_flag_set())) {
            ++n_flagged;
        }
    }
    if (Utilities::MPI::sum(n_flagged, MPI_COMM_WORLD) == 0) {
        return false;
    }

    parallel::distributed::SolutionTransfer<dim, TrilinosWrappers::MPI::Vector> transfer(*dof_handler);
    transfer.prepare_for_coarsening_and_refinement(solution_old);
    mesh->execute_coarsening_and_refinement();
    dof_handler->distribute_dofs(*fe);

    setup_system();
    transfer.interpolate(solution_owned);
    constraints.distribute(solution_owned);
    solution_old = solution_owned;

    return mesh->n_global_active_cells() != n_cells_before;
}
