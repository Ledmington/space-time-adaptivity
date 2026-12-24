#include "Heat.hpp"

#include <deal.II/distributed/shared_tria.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/numerics/fe_field_function.h>

void HeatSimplex::create_mesh() {
    GridIn<dim> grid_in;
    grid_in.attach_triangulation(mesh_coarse);

    std::ifstream mesh_file(mesh_file_name);
    grid_in.read_msh(mesh_file);

    mesh = build_mesh(level);
}

void HeatSimplex::create_fe() {
    fe = std::make_unique<FE_SimplexP<dim>>(r);
    quadrature = std::make_unique<QGaussSimplex<dim>>(r + 1);
    face_quadrature = std::make_unique<QGaussSimplex<dim - 1>>(r + 1);
    mapping = std::make_unique<MappingFE<dim>>(FE_SimplexP<dim>(1));
}

std::unique_ptr<parallel::TriangulationBase<Heat::dim>> HeatSimplex::build_mesh(const unsigned int &level) const {
    auto mesh_parallel = std::make_unique<parallel::shared::Triangulation<dim>>(MPI_COMM_WORLD);
    mesh_parallel->copy_triangulation(mesh_coarse);
    mesh_parallel->refine_global(level);
    return mesh_parallel;
}

bool HeatSimplex::remesh(const Vector<double> &indicators, const double &lower, const double &upper, bool allow_refine,
                         bool allow_coarsen) {
    // deal.II 9.5 cannot coarsen simplices, so both directions rebuild the mesh from mesh_coarse.
    const double estimate = Utilities::MPI::sum(indicators.l1_norm(), MPI_COMM_WORLD);
    unsigned int new_level = level;
    if (allow_refine && estimate > upper && level < max_level && dof_handler->n_dofs() < max_dofs) {
        ++new_level;
    } else if (allow_coarsen && estimate < lower && level > min_level) {
        --new_level;
    } else {
        return false;
    }

    auto new_mesh = build_mesh(new_level);
    auto new_dof_handler = std::make_unique<DoFHandler<dim>>(*new_mesh);
    new_dof_handler->distribute_dofs(*fe);

    // u_h^{n-1} with every entry on every process, so that it can be evaluated on any cell of the old mesh.
    TrilinosWrappers::MPI::Vector solution_old_owned(dof_handler->locally_owned_dofs(), MPI_COMM_WORLD);
    solution_old_owned = solution_old;
    TrilinosWrappers::MPI::Vector solution_old_full(dof_handler->locally_owned_dofs(),
                                                    complete_index_set(dof_handler->n_dofs()), MPI_COMM_WORLD);
    solution_old_full = solution_old_owned;

    // Nodal interpolation of u_h^{n-1} on the new mesh; each process fills its locally owned DoFs.
    TrilinosWrappers::MPI::Vector new_solution_old(new_dof_handler->locally_owned_dofs(), MPI_COMM_WORLD);
    {
        const Functions::FEFieldFunction<dim, TrilinosWrappers::MPI::Vector> old_field(*dof_handler, solution_old_full,
                                                                                       *mapping);
        VectorTools::interpolate(*mapping, *new_dof_handler, old_field, new_solution_old);
    }

    // Locals are destroyed in reverse order: the old DoF handler goes before the old mesh it points to.
    std::swap(mesh, new_mesh);
    std::swap(dof_handler, new_dof_handler);
    level = new_level;

    setup_system();
    solution_owned = new_solution_old;
    solution_old = solution_owned;

    return true;
}
