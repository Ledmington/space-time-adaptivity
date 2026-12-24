#include "Heat.hpp"

#include <deal.II/numerics/error_estimator.h>

#include <chrono>

#include <algorithm>

void Heat::setup() {
    std::cout << "===============================================" << std::endl;

    // Create the mesh.
    {
        std::cout << "Initializing the mesh" << std::endl;

        create_mesh();

        std::cout << "  Number of elements = " << mesh->n_global_active_cells() << std::endl;
    }

    std::cout << "-----------------------------------------------" << std::endl;

    // Initialize the finite element space.
    {
        std::cout << "Initializing the finite element space" << std::endl;

        create_fe();

        std::cout << "  Degree                     = " << fe->degree << std::endl;
        std::cout << "  DoFs per cell              = " << fe->dofs_per_cell << std::endl;
        std::cout << "  Quadrature points per cell = " << quadrature->size() << std::endl;
    }

    std::cout << "-----------------------------------------------" << std::endl;

    // Initialize the DoF handler.
    {
        std::cout << "Initializing the DoF handler" << std::endl;

        dof_handler = std::make_unique<DoFHandler<dim>>(*mesh);
        dof_handler->distribute_dofs(*fe);

        std::cout << "  Number of DoFs = " << dof_handler->n_dofs() << std::endl;
    }

    std::cout << "-----------------------------------------------" << std::endl;

    // Initialize the linear system.
    {
        std::cout << "Initializing the linear system" << std::endl;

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

void Heat::output() {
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

        // int_K (f_mean - (u^n - u^{n-1}) / tau) dx  ==  |K| * Pi_K(f - du/dt)
        double r_K = 0.0;
        for (unsigned int q = 0; q < n_q; ++q) {
            const Point<dim> &x = fe_values.quadrature_point(q);
            const double f_mean = 0.5 * (f(x, time - delta_t) + f(x, time));  // trapezoid in time
            r_K += (f_mean - (u_new[q] - u_old[q]) / delta_t) * fe_values.JxW(q);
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
            const double delta_f = f(x, time - delta_t) - f(x, time);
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

        VectorTools::interpolate(*mapping, *dof_handler, FunctionU0(u0), solution_owned);
        constraints.distribute(solution_owned);
        solution = solution_owned;
        solution_old = solution;

        time = 0.0;
        timestep_number = 0;

        // Output initial condition.
        output();
    }

    std::cout << "===============================================" << std::endl;

    Vector<double> eta_cells;
    Vector<double> epsilon_cells;

        // Time-stepping loop.
    while (time < T - 1e-12) {
        const double t_old = time;
        unsigned int sub_iter = 0;
        bool need_coarsen = false;
        Vector<double> space_indicators;
        double last_left_bound = 0.0;
        double last_right_bound = 0.0;
        double next_delta_t = delta_t;
        double assemble_time = 0.0;
        double solve_time = 0.0;
        size_t cg_iterations = 0;

        while (true) {
            const double saved_dt = std::clamp(delta_t, dt_min, dt_max);
            const double step_dt = std::min(saved_dt, T - t_old);
            const bool is_final_clamped = (step_dt < saved_dt);

            delta_t = step_dt;
            time = t_old + step_dt;

            auto start = std::chrono::high_resolution_clock::now();
            assemble();
            assemble_time = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                    std::chrono::high_resolution_clock::now() - start)
                                                    .count()) /
                            1'000'000'000.0;

            start = std::chrono::high_resolution_clock::now();
            cg_iterations = solve_linear_system();
            solve_time = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 std::chrono::high_resolution_clock::now() - start)
                                                 .count()) /
                         1'000'000'000.0;

            const double eta_n_2 = compute_eta_squared(eta_cells);
            const double epsilon_n_2 = compute_epsilon_squared(epsilon_cells);
            const double gamma_n_2 = compute_gamma_squared();

            std::cout << " | " << std::scientific << eta_n_2 << " | " << std::scientific << epsilon_n_2 << " | "
                      << std::scientific << gamma_n_2 << " | \n";

            const double time_error_estimate = 0.5 * omega_epsilon * epsilon_n_2 + omega_gamma * gamma_n_2;
            const double space_error_estimate = omega_eta * eta_n_2 + 0.5 * omega_epsilon * epsilon_n_2;

            // Floor the reference norm to prevent dt collapse when ||grad u|| ~ 0 (e.g. u0 = 0).
            const double grad_norm_squared = compute_grad_norm_squared();
            const double ref_norm_sq = std::max(grad_norm_squared, step_dt * grad_norm_floor);
            const double left_bound = (1.0 - alpha) * (1.0 - alpha) * tolerance * tolerance * ref_norm_sq;
            const double right_bound = (1.0 + alpha) * (1.0 + alpha) * tolerance * tolerance * ref_norm_sq;

            if (sub_iter < max_sub_iters) {
                if (time_error_estimate < left_bound && !is_final_clamped && saved_dt < dt_max) {
                    delta_t = std::min(2.0 * saved_dt, dt_max);
                    time = t_old;
                    ++sub_iter;
                    std::cout << "Doubling the time step to " << delta_t << "\n";
                    continue;
                }
                if (time_error_estimate > right_bound && saved_dt > dt_min) {
                    delta_t = std::max(0.5 * saved_dt, dt_min);
                    time = t_old;
                    ++sub_iter;
                    std::cout << "Halving the time step to " << delta_t << "\n";
                    continue;
                }
            }

            // Refine and retry if the mesh is too coarse and can still change.
            if (sub_iter < max_sub_iters && space_error_estimate > right_bound) {
                space_indicators.reinit(eta_cells.size());
                space_indicators.add(omega_eta, eta_cells, 0.5 * omega_epsilon, epsilon_cells);
                if (remesh(space_indicators, left_bound, right_bound, /*allow_refine=*/true,
                           /*allow_coarsen=*/false)) {
                    delta_t = saved_dt;
                    time = t_old;
                    ++sub_iter;
                    std::cout << "Refined: " << mesh->n_global_active_cells() << " elements, "
                              << dof_handler->n_dofs() << " DoFs\n";
                    continue;
                }
            }

            // Accept the step first if the mesh is too fine, then coarsen for the next step.
            if (space_error_estimate < left_bound) {
                space_indicators.reinit(eta_cells.size());
                space_indicators.add(omega_eta, eta_cells, 0.5 * omega_epsilon, epsilon_cells);
                last_left_bound = left_bound;
                last_right_bound = right_bound;
                need_coarsen = true;
            }

            next_delta_t = saved_dt;
            break;
        }

        solution_old = solution;
        ++timestep_number;

        auto start = std::chrono::high_resolution_clock::now();
        output();
        const double output_time = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                           std::chrono::high_resolution_clock::now() - start)
                                                           .count()) /
                                   1'000'000'000.0;

        // Restore nominal delta_t after output() so the exported delta_t_field reflects step_dt.
        delta_t = next_delta_t;

        std::cout << "Timestep " << std::setw(3) << timestep_number << " | time = " << std::setw(5) << std::fixed
                  << std::setprecision(3) << time << " | " << std::setw(2) << cg_iterations
                  << " CG iterations | Assemble: " << assemble_time << "s | Solve: " << solve_time
                  << "s | Output: " << output_time << "s\n";

        if (need_coarsen && time < T - 1e-12) {
            if (remesh(space_indicators, last_left_bound, last_right_bound, /*allow_refine=*/false,
                       /*allow_coarsen=*/true)) {
                std::cout << "Coarsened: " << mesh->n_global_active_cells() << " elements, "
                          << dof_handler->n_dofs() << " DoFs\n";
            }
        }
    }
}
