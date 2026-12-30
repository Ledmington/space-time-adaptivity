#include "Heat.hpp"

#include <deal.II/distributed/solution_transfer.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/numerics/error_estimator.h>

#include <chrono>

void Heat::create_mesh() {
    mesh = std::make_unique<parallel::distributed::Triangulation<dim>>(MPI_COMM_WORLD);

    // Every process reads the whole coarse mesh; p4est then distributes its refinements.
    GridIn<dim> grid_in;
    grid_in.attach_triangulation(*mesh);

    std::ifstream mesh_file(mesh_file_name);
    grid_in.read_msh(mesh_file);
}

void Heat::create_fe() {
    fe = std::make_unique<FE_Q<dim>>(r);
    quadrature = std::make_unique<QGauss<dim>>(r + 1);
    face_quadrature = std::make_unique<QGauss<dim - 1>>(r + 1);
    mapping = std::make_unique<MappingQ<dim>>(1);
}

void Heat::setup() {
    pcout << "===============================================" << std::endl;

    // Create the mesh.
    {
        pcout << "Initializing the mesh" << std::endl;
        create_mesh();
        pcout << "  Number of elements = " << mesh->n_global_active_cells() << std::endl;
    }

    pcout << "-----------------------------------------------" << std::endl;

    // Initialize the finite element space.
    {
        pcout << "Initializing the finite element space" << std::endl;
        create_fe();
        pcout << "  Degree                     = " << fe->degree << std::endl;
        pcout << "  DoFs per cell              = " << fe->dofs_per_cell << std::endl;
        pcout << "  Quadrature points per cell = " << quadrature->size() << std::endl;
    }

    pcout << "-----------------------------------------------" << std::endl;

    // Initialize the DoF handler.
    {
        pcout << "Initializing the DoF handler" << std::endl;
        dof_handler = std::make_unique<DoFHandler<dim>>(*mesh);
        dof_handler->distribute_dofs(*fe);
        pcout << "  Number of DoFs = " << dof_handler->n_dofs() << std::endl;
    }

    pcout << "-----------------------------------------------" << std::endl;

    // Initialize the linear system.
    {
        pcout << "Initializing the linear system" << std::endl;
        setup_system();
    }
}

void Heat::setup_system() {
    const IndexSet locally_owned_dofs = dof_handler->locally_owned_dofs();
    const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(*dof_handler);

    constraints.clear();
    constraints.reinit(locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(*dof_handler, constraints);
    constraints.close();

    TrilinosWrappers::SparsityPattern sparsity(locally_owned_dofs, MPI_COMM_WORLD);
    DoFTools::make_sparsity_pattern(*dof_handler, sparsity, constraints, /* keep_constrained_dofs = */ false);
    sparsity.compress();

    system_matrix.reinit(sparsity);
    system_rhs.reinit(locally_owned_dofs, MPI_COMM_WORLD);
    solution_owned.reinit(locally_owned_dofs, MPI_COMM_WORLD);
    solution.reinit(locally_owned_dofs, locally_relevant_dofs, MPI_COMM_WORLD);
    solution_old.reinit(locally_owned_dofs, locally_relevant_dofs, MPI_COMM_WORLD);
}

void Heat::assemble() {
    // Number of local DoFs for each element.
    const unsigned int dofs_per_cell = fe->dofs_per_cell;

    // Number of quadrature points for each element.
    const unsigned int n_q = quadrature->size();

    FEValues<dim> fe_values(*mapping, *fe, *quadrature,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    // Local matrix and vector.
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    std::vector<types::global_dof_index> dof_indices(dofs_per_cell);

    // Reset the global matrix and vector, just in case.
    system_matrix = 0.0;
    system_rhs = 0.0;

    // Evaluation of the old solution on quadrature nodes of current cell.
    std::vector<double> solution_old_values(n_q);

    // Evaluation of the gradient of the old solution on quadrature nodes of
    // current cell.
    std::vector<Tensor<1, dim>> solution_old_grads(n_q);

    for (const auto &cell : dof_handler->active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }

        fe_values.reinit(cell);

        cell_matrix = 0.0;
        cell_rhs = 0.0;

        // Evaluate the old solution and its gradient on quadrature nodes.
        fe_values.get_function_values(solution_old, solution_old_values);
        fe_values.get_function_gradients(solution_old, solution_old_grads);

        for (unsigned int q = 0; q < n_q; ++q) {
            const double f_old_loc = f(fe_values.quadrature_point(q), time - delta_t);
            const double f_new_loc = f(fe_values.quadrature_point(q), time);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                    // Time derivative.
                    cell_matrix(i, j) +=
                        (1.0 / delta_t) * fe_values.shape_value(i, q) * fe_values.shape_value(j, q) * fe_values.JxW(q);

                    // Diffusion.
                    cell_matrix(i, j) += theta * mu *
                                         scalar_product(fe_values.shape_grad(i, q), fe_values.shape_grad(j, q)) *
                                         fe_values.JxW(q);
                }

                // Time derivative.
                cell_rhs(i) +=
                    (1.0 / delta_t) * fe_values.shape_value(i, q) * solution_old_values[q] * fe_values.JxW(q);

                // Diffusion.
                cell_rhs(i) -= (1.0 - theta) * mu * scalar_product(fe_values.shape_grad(i, q), solution_old_grads[q]) *
                               fe_values.JxW(q);

                // Forcing term.
                cell_rhs(i) +=
                    (theta * f_new_loc + (1.0 - theta) * f_old_loc) * fe_values.shape_value(i, q) * fe_values.JxW(q);
            }
        }

        cell->get_dof_indices(dof_indices);

        constraints.distribute_local_to_global(cell_matrix, cell_rhs, dof_indices, system_matrix, system_rhs);
    }

    system_matrix.compress(VectorOperation::add);
    system_rhs.compress(VectorOperation::add);

    // Homogeneous Neumann boundary conditions: we do nothing.
}

// Returns the number of solver iterations
size_t Heat::solve_linear_system() {
    TrilinosWrappers::PreconditionSSOR preconditioner;
    preconditioner.initialize(system_matrix, TrilinosWrappers::PreconditionSSOR::AdditionalData(1.0));

    ReductionControl solver_control(/* maxiter = */ 10000,
                                    /* tolerance = */ 1.0e-16,
                                    /* reduce = */ 1.0e-6);

    SolverCG<TrilinosWrappers::MPI::Vector> solver(solver_control);

    solver.solve(system_matrix, solution_owned, system_rhs, preconditioner);
    constraints.distribute(solution_owned);
    solution = solution_owned;

    return solver_control.last_step();
}

void Heat::output(const Vector<float> &cell_marks, const double &estimated_relative_error) {
    DataOut<dim> data_out;

    data_out.add_data_vector(*dof_handler, solution, "solution");

    // Add vector for parallel partition.
    Vector<float> partitioning(mesh->n_active_cells());
    partitioning = static_cast<float>(mpi_rank);
    data_out.add_data_vector(partitioning, "partitioning");

    // Time step that produced this solution, constant on the mesh.
    Vector<float> delta_t_field(mesh->n_active_cells());
    delta_t_field = static_cast<float>(delta_t);
    data_out.add_data_vector(delta_t_field, "delta_t");

    data_out.add_data_vector(cell_marks, "refinement_mark");

    // Estimated relative error (4.1) from time 0 to the current time, constant on the mesh.
    Vector<float> error_field(mesh->n_active_cells());
    error_field = static_cast<float>(estimated_relative_error);
    data_out.add_data_vector(error_field, "estimated_relative_error");

    data_out.build_patches(*mapping);

    const std::filesystem::path mesh_path(mesh_file_name);
    const std::string output_file_name = "output-" + mesh_path.stem().string();

    const std::string output_folder = (std::filesystem::path(output_directory_name) / "").string();

    // Fixed width: the number of steps is not known in advance with an adaptive time step.
    const std::string pvtu_file_name =
        data_out.write_vtu_with_pvtu_record(/* folder = */ output_folder,
                                            /* basename = */ output_file_name,
                                            /* index = */ timestep_number, MPI_COMM_WORLD,
                                            /* n_digits_for_counter = */ 6);

    // Rewritten at every step, so that it is usable while the simulation runs.
    pvd_records.emplace_back(time, pvtu_file_name);
    if (mpi_rank == 0) {
        std::ofstream pvd_file(output_folder + output_file_name + ".pvd");
        DataOutBase::write_pvd_record(pvd_file, pvd_records);
    }
}

Vector<float> Heat::mark_cells(const Vector<double> &indicators, const double &lower, const double &upper) const {
    // Equidistribution: each cell should carry 1/N of the bounds on the total estimate.
    const double n_cells = static_cast<double>(mesh->n_global_active_cells());
    Vector<float> marks(mesh->n_active_cells());
    for (const auto &cell : mesh->active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }
        const unsigned int i = cell->active_cell_index();
        if (indicators[i] > upper / n_cells) {
            marks[i] = 1.0f;
        } else if (indicators[i] < lower / n_cells) {
            marks[i] = -1.0f;
        }
    }
    return marks;
}

// Returns true if the mesh actually changed, false otherwise
bool Heat::remesh(const Vector<double> &indicators, const double &lower, const double &upper) {
    const Vector<float> marks = mark_cells(indicators, lower, upper);
    for (const auto &cell : mesh->active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }
        const float mark = marks[cell->active_cell_index()];
        if (mark > 0) {
            cell->set_refine_flag();
        } else if (mark < 0) {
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

    return true;
}

double Heat::compute_eta_squared(Vector<double> &eta_cells) const {
    // Edge term: kelly[K]^2 = 1/2 sum_l |l|^2 J_l^2
    Vector<float> kelly(mesh->n_active_cells());
    const std::map<types::boundary_id, const Function<dim> *> no_neumann;  // boundary edges: J = 0, as in (2.10)
    KellyErrorEstimator<dim>::estimate(*mapping, *dof_handler, *face_quadrature, no_neumann, solution, kelly,
                                       ComponentMask(), nullptr, numbers::invalid_unsigned_int,
                                       numbers::invalid_subdomain_id, numbers::invalid_material_id,
                                       KellyErrorEstimator<dim>::Strategy::face_diameter_over_twice_max_degree);

    FEValues<dim> fe_values(*mapping, *fe, *quadrature, update_values | update_quadrature_points | update_JxW_values);
    const unsigned int n_q = quadrature->size();
    std::vector<double> u_old(n_q);
    std::vector<double> u_new(n_q);

    eta_cells.reinit(mesh->n_active_cells());
    for (const auto &cell : dof_handler->active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }

        fe_values.reinit(cell);
        fe_values.get_function_values(solution, u_new);
        fe_values.get_function_values(solution_old, u_old);

        // int_K (f_mean - (u^n - u^{n-1}) / tau) / mu dx  ==  |K| * Pi_K(f - du/dt) / mu
        // Picasso 1998 has mu = 1; bounding ||grad e|| for any mu divides the residual by mu, but not the edge jumps.
        double r_K = 0.0;
        for (unsigned int q = 0; q < n_q; ++q) {
            const Point<dim> &x = fe_values.quadrature_point(q);
            const double f_mean = 0.5 * (f(x, time - delta_t) + f(x, time));  // trapezoid in time
            r_K += (f_mean - (u_new[q] - u_old[q]) / delta_t) / mu * fe_values.JxW(q);
        }
        const double edge = kelly[cell->active_cell_index()];
        eta_cells[cell->active_cell_index()] = delta_t * (r_K * r_K + edge * edge);
    }
    return Utilities::MPI::sum(eta_cells.l1_norm(), MPI_COMM_WORLD);
}

double Heat::compute_epsilon_squared(Vector<double> &epsilon_cells) const {
    FEValues<dim> fe_values(*mapping, *fe, *quadrature, update_gradients | update_JxW_values);
    const unsigned int n_q = quadrature->size();
    std::vector<Tensor<1, dim>> grad_u_old(n_q);
    std::vector<Tensor<1, dim>> grad_u_new(n_q);

    epsilon_cells.reinit(mesh->n_active_cells());
    for (const auto &cell : dof_handler->active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }

        fe_values.reinit(cell);
        fe_values.get_function_gradients(solution, grad_u_new);
        fe_values.get_function_gradients(solution_old, grad_u_old);

        for (unsigned int q = 0; q < n_q; ++q) {
            const Tensor<1, dim> delta_grad = grad_u_new[q] - grad_u_old[q];
            epsilon_cells[cell->active_cell_index()] += delta_t * (delta_grad * delta_grad) * fe_values.JxW(q);
        }
    }
    return Utilities::MPI::sum(epsilon_cells.l1_norm(), MPI_COMM_WORLD);
}

double Heat::compute_gamma_squared() const {
    FEValues<dim> fe_values(*mapping, *fe, *quadrature, update_quadrature_points | update_JxW_values);
    const unsigned int n_q = quadrature->size();

    double gamma2 = 0.0;
    for (const auto &cell : dof_handler->active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }

        fe_values.reinit(cell);

        for (unsigned int q = 0; q < n_q; ++q) {
            const Point<dim> &x = fe_values.quadrature_point(q);
            const double delta_f = (f(x, time - delta_t) - f(x, time)) / mu;  // 1 / mu as in compute_eta_squared
            // Trapezoidal rule in time: the term at t^n is 0
            gamma2 += 0.5 * delta_t * delta_f * delta_f * fe_values.JxW(q);
        }
    }
    return Utilities::MPI::sum(gamma2, MPI_COMM_WORLD);
}

// int_{t^{n-1}}^{t^n} ||grad u_{h tau}(., t)||^2_{0,Omega} dt, exact (integrand is quadratic in t)
double Heat::compute_grad_norm_squared() const {
    FEValues<dim> fe_values(*mapping, *fe, *quadrature, update_gradients | update_JxW_values);
    const unsigned int n_q = quadrature->size();
    std::vector<Tensor<1, dim>> grad_u_old(n_q);
    std::vector<Tensor<1, dim>> grad_u_new(n_q);

    double integral = 0.0;
    for (const auto &cell : dof_handler->active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }

        fe_values.reinit(cell);
        fe_values.get_function_gradients(solution, grad_u_new);
        fe_values.get_function_gradients(solution_old, grad_u_old);

        for (unsigned int q = 0; q < n_q; ++q) {
            const Tensor<1, dim> &a = grad_u_old[q];
            const Tensor<1, dim> &b = grad_u_new[q];
            integral += delta_t / 3.0 * (a * a + a * b + b * b) * fe_values.JxW(q);
        }
    }
    return Utilities::MPI::sum(integral, MPI_COMM_WORLD);
}

void Heat::run() {
    // Setup initial conditions.
    {
        setup();

        VectorTools::interpolate(*mapping, *dof_handler, ScalarFunctionFromFunctionObject<dim>(u0), solution_owned);
        constraints.distribute(solution_owned);
        solution = solution_owned;
        solution_old = solution;

        time = 0.0;
        timestep_number = 0;

        // Output initial condition. No error estimate yet: all cells are marked as OK.
        // The relative error is undefined here: 1 (100%) is a placeholder .
        output(Vector<float>(mesh->n_active_cells()), 1.0);
    }

    pcout << "===============================================" << std::endl;

    Vector<double> eta_cells;
    Vector<double> epsilon_cells;

    // Whether the time step was already halved while computing the current step.
    bool halved = false;

    // Numerator and denominator (squared) of the estimated relative error (4.1), summed over the accepted steps.
    double estimated_error_squared = 0.0;
    double total_grad_norm_squared = 0.0;

    // Time-stepping loop.
    while (time < T - 0.5 * delta_t) {
        time += delta_t;

        auto start = std::chrono::high_resolution_clock::now();
        assemble();
        const double assemble_time = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                             std::chrono::high_resolution_clock::now() - start)
                                                             .count()) /
                                     1'000'000'000.0;

        start = std::chrono::high_resolution_clock::now();
        const size_t cg_iterations = solve_linear_system();
        const double solve_time = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                          std::chrono::high_resolution_clock::now() - start)
                                                          .count()) /
                                  1'000'000'000.0;

        // Compute (eta^n)^2
        const double eta_n_2 = compute_eta_squared(eta_cells);

        // Compute (epsilon^n)^2
        const double epsilon_n_2 = compute_epsilon_squared(epsilon_cells);

        // Compute (gamma^n)^2
        const double gamma_n_2 = compute_gamma_squared();

        const double time_error_estimate = 0.5 * omega_epsilon * epsilon_n_2 + omega_gamma * gamma_n_2;
        const double space_error_estimate = omega_eta * eta_n_2 + 0.5 * omega_epsilon * epsilon_n_2;

        // Estimated relative error (4.1) from time 0 to the current time, as if this step were accepted.
        const double grad_norm_squared = compute_grad_norm_squared();
        const double step_error_squared = omega_eta * eta_n_2 + omega_epsilon * epsilon_n_2 + omega_gamma * gamma_n_2;
        const double estimated_relative_error =
            std::sqrt((estimated_error_squared + step_error_squared) / (total_grad_norm_squared + grad_norm_squared));

        // Compute left-bound (lower-bound) and right-bound (upper-bound)
        // Not in the paper: the gradient norm is never taken smaller than min_gradient. Fixes problems with constant
        // initial conditions. An alternative fix would be to skip the time error estimates at the very first steps.
        constexpr double min_gradient = 1.0e-4;
        const double reference_squared = std::max(grad_norm_squared, delta_t * min_gradient * min_gradient);
        const double left_bound = (1.0 - alpha) * (1.0 - alpha) * tolerance * tolerance * reference_squared;
        const double right_bound = (1.0 + alpha) * (1.0 + alpha) * tolerance * tolerance * reference_squared;

        pcout << "timestep " << std::setw(4) << timestep_number << std::fixed << std::setprecision(6)
              << " | time=" << time << std::scientific << std::setprecision(3) << " | eta^2=" << eta_n_2
              << " | epsilon^2=" << epsilon_n_2 << " | gamma^2=" << gamma_n_2
              << " | e.r.e.=" << estimated_relative_error << " | bounds=[" << left_bound << ", " << right_bound
              << "] | assemble=" << std::fixed << assemble_time << "s | solve=" << solve_time << "s (" << std::setw(3)
              << cg_iterations << " CG iterations) | ";

        // After a halving, never double again: the doubled time step was already rejected as too large, so retrying it
        // would loop forever. Keep the halved one, even if its error is below the lower bound.
        const bool too_small = time_error_estimate < left_bound && !halved;

        if (too_small || time_error_estimate > right_bound) {
            time -= delta_t;  // reject: back to t^{n-1}; u_h^{n-1} is still in solution_old

            if (too_small) {
                delta_t *= 2.0;
                pcout << "doubled delta_t=" << std::scientific << delta_t << "\n";
            } else {
                delta_t /= 2.0;
                halved = true;
                pcout << "halved delta_t=" << std::scientific << delta_t << "\n";
            }
            continue;
        }

        // Cellwise contributions to space_error_estimate.
        Vector<double> space_indicators(eta_cells.size());
        space_indicators.add(omega_eta, eta_cells, 0.5 * omega_epsilon, epsilon_cells);

        if (space_error_estimate < left_bound || space_error_estimate > right_bound) {
            // Reject only if the mesh can change; otherwise accept the step as it is.
            if (remesh(space_indicators, left_bound, right_bound)) {
                time -= delta_t;  // u_h^{n-1} was moved onto the new mesh
                pcout << "remeshed: " << mesh->n_global_active_cells() << " cells, " << dof_handler->n_dofs()
                      << " DoFs\n";
                continue;
            }
        }

        solution_old = solution;
        halved = false;
        estimated_error_squared += step_error_squared;
        total_grad_norm_squared += grad_norm_squared;

        ++timestep_number;

        start = std::chrono::high_resolution_clock::now();
        output(mark_cells(space_indicators, left_bound, right_bound), estimated_relative_error);
        const double output_time = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                           std::chrono::high_resolution_clock::now() - start)
                                                           .count()) /
                                   1'000'000'000.0;

        pcout << "accepted | output=" << output_time << "s\n";
    }
}
