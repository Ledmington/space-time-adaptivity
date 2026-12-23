#include "Heat.hpp"

#include <deal.II/numerics/error_estimator.h>

#include <chrono>

void Heat::setup() {
    pcout << "===============================================" << std::endl;

    // Create the mesh.
    {
        pcout << "Initializing the mesh" << std::endl;

        // p4est: every process reads the coarse mesh (quadrilaterals only),
        // the partitioning is automatic.
        GridIn<dim> grid_in;
        grid_in.attach_triangulation(mesh);

        std::ifstream mesh_file(mesh_file_name);
        grid_in.read_msh(mesh_file);

        pcout << "  Number of elements = " << mesh.n_global_active_cells() << std::endl;
    }

    pcout << "-----------------------------------------------" << std::endl;

    // Initialize the finite element space.
    {
        pcout << "Initializing the finite element space" << std::endl;

        fe = std::make_unique<FE_Q<dim>>(r);

        pcout << "  Degree                     = " << fe->degree << std::endl;
        pcout << "  DoFs per cell              = " << fe->dofs_per_cell << std::endl;

        quadrature = std::make_unique<QGauss<dim>>(r + 1);

        pcout << "  Quadrature points per cell = " << quadrature->size() << std::endl;
    }

    pcout << "-----------------------------------------------" << std::endl;

    // Initialize the DoF handler, constraints and linear system.
    {
        pcout << "Initializing the DoF handler and the linear system" << std::endl;

        dof_handler.reinit(mesh);
        setup_system();

        pcout << "  Number of DoFs = " << dof_handler.n_dofs() << std::endl;
    }
}

void Heat::setup_system() {
    dof_handler.distribute_dofs(*fe);

    const IndexSet owned = dof_handler.locally_owned_dofs();
    const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);

    constraints.clear();
    constraints.reinit(relevant);
    DoFTools::make_hanging_node_constraints(dof_handler, constraints);
    constraints.close();

    TrilinosWrappers::SparsityPattern sparsity(owned, owned, relevant, MPI_COMM_WORLD);
    DoFTools::make_sparsity_pattern(dof_handler, sparsity, constraints, false);
    sparsity.compress();

    system_matrix.reinit(sparsity);
    system_rhs.reinit(owned, MPI_COMM_WORLD);
    solution_owned.reinit(owned, MPI_COMM_WORLD);
    solution.reinit(owned, relevant, MPI_COMM_WORLD);
    solution_old.reinit(owned, relevant, MPI_COMM_WORLD);
}
void Heat::assemble() {
    // Number of local DoFs for each element.
    const unsigned int dofs_per_cell = fe->dofs_per_cell;

    // Number of quadrature points for each element.
    const unsigned int n_q = quadrature->size();

    FEValues<dim> fe_values(*fe, *quadrature,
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

    for (const auto &cell : dof_handler.active_cell_iterators()) {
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

    return solver_control.last_step();
}

void Heat::output() const {
    DataOut<dim> data_out;

    data_out.add_data_vector(dof_handler, solution, "solution");

    // Add vector for parallel partition.
    std::vector<unsigned int> partition_int(mesh.n_active_cells());
    GridTools::get_subdomain_association(mesh, partition_int);
    const Vector<double> partitioning(partition_int.begin(), partition_int.end());
    data_out.add_data_vector(partitioning, "partitioning");

    data_out.build_patches();

    const std::filesystem::path mesh_path(mesh_file_name);
    const std::string output_file_name = "output-" + mesh_path.stem().string();

    const std::string output_folder = (std::filesystem::path(output_directory_name) / "").string();

    // Pad the timestep index with zeros so that all files have the same width.
    const unsigned int n_timesteps = static_cast<unsigned int>(std::ceil(T / delta_t));
    const unsigned int n_digits = Utilities::needed_digits(n_timesteps);

    data_out.write_vtu_with_pvtu_record(/* folder = */ output_folder,
                                        /* basename = */ output_file_name,
                                        /* index = */ timestep_number, MPI_COMM_WORLD,
                                        /* n_digits_for_counter = */ n_digits);
}
void Heat::adapt_mesh(const double refine_fraction, const double coarsen_fraction) {
    parallel::distributed::GridRefinement::refine_and_coarsen_fixed_fraction(
        mesh, eta_per_cell, refine_fraction, coarsen_fraction);

    for (const auto &cell : mesh.active_cell_iterators())
        if (cell->level() >= static_cast<int>(max_level))
            cell->clear_refine_flag();

    parallel::distributed::SolutionTransfer<dim, TrilinosWrappers::MPI::Vector>
        transfer(dof_handler);

    mesh.prepare_coarsening_and_refinement();
    transfer.prepare_for_coarsening_and_refinement(solution_old);
    mesh.execute_coarsening_and_refinement();

    setup_system();

    TrilinosWrappers::MPI::Vector tmp(solution_owned);
    transfer.interpolate(tmp);
    constraints.distribute(tmp);
    solution_old = tmp;
}
double Heat::compute_eta_squared() const {
    // Edge term: kelly[K]^2 = 1/2 sum_l |l|^2 J_l^2
    Vector<float> kelly(mesh.n_active_cells());
    
    const std::map<types::boundary_id, const Function<dim> *> no_neumann;  // boundary edges: J = 0, as in (2.10)
    
    KellyErrorEstimator<dim>::estimate(
    
        MappingQ1<dim>(), dof_handler, QGauss<dim - 1>(fe->degree + 1), no_neumann, solution,
        kelly, ComponentMask(), nullptr, numbers::invalid_unsigned_int, numbers::invalid_subdomain_id,
        numbers::invalid_material_id, KellyErrorEstimator<dim>::Strategy::face_diameter_over_twice_max_degree);

    FEValues<dim> fe_values(*fe, *quadrature, update_values | update_quadrature_points | update_JxW_values);
    
    const unsigned int n_q = quadrature->size();
    
    std::vector<double> u_old(n_q);
    
    std::vector<double> u_new(n_q);

    double eta2 = 0.0;
    eta_per_cell.reinit(mesh.n_active_cells());
    for (const auto &cell : dof_handler.active_cell_iterators()) {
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
        const double eta_K_2 = delta_t * (r_K * r_K + edge * edge);
        eta_per_cell[cell->active_cell_index()] = eta_K_2;
        eta2 += eta_K_2;
    }
    return Utilities::MPI::sum(eta2, MPI_COMM_WORLD);
}

double Heat::compute_epsilon_squared() const {
    FEValues<dim> fe_values(*fe, *quadrature, update_gradients | update_JxW_values);
    const unsigned int n_q = quadrature->size();
    std::vector<Tensor<1, dim>> grad_u_old(n_q);
    std::vector<Tensor<1, dim>> grad_u_new(n_q);

    double epsilon2 = 0.0;
    for (const auto &cell : dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
            continue;
        }

        fe_values.reinit(cell);
        fe_values.get_function_gradients(solution, grad_u_new);
        fe_values.get_function_gradients(solution_old, grad_u_old);

        for (unsigned int q = 0; q < n_q; ++q) {
            const Tensor<1, dim> delta_grad = grad_u_new[q] - grad_u_old[q];
            epsilon2 += delta_t * (delta_grad * delta_grad) * fe_values.JxW(q);
        }
    }
    return Utilities::MPI::sum(epsilon2, MPI_COMM_WORLD);
}

double Heat::compute_gamma_squared() const {
    FEValues<dim> fe_values(*fe, *quadrature, update_quadrature_points | update_JxW_values);
    const unsigned int n_q = quadrature->size();

    double gamma2 = 0.0;
    for (const auto &cell : dof_handler.active_cell_iterators()) {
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
    FEValues<dim> fe_values(*fe, *quadrature, update_gradients | update_JxW_values);
    const unsigned int n_q = quadrature->size();
    std::vector<Tensor<1, dim>> grad_u_old(n_q);
    std::vector<Tensor<1, dim>> grad_u_new(n_q);

    double integral = 0.0;
    for (const auto &cell : dof_handler.active_cell_iterators()) {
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

        VectorTools::interpolate(dof_handler, FunctionU0(), solution_owned);
        constraints.distribute(solution_owned);
        solution = solution_owned;
        solution_old = solution;

        time = 0.0;
        timestep_number = 0;

        // Output initial condition.
        output();
    }

    pcout << "===============================================" << std::endl;

    // Discretional parameters defined in (4.2)
    const double alpha = 0.5;
    assert(alpha > 0.0 && alpha < 1.0);
    const double tolerance = 0.1;
    assert(tolerance > 0.0);

    // Adaptive algorithm weights
    const double omega_eta = 1.0;
    assert(omega_eta > 0.0 && omega_eta <= 1.0);
    const double omega_epsilon = 1.0;
    assert(omega_epsilon > 0.0 && omega_epsilon <= 1.0);
    const double omega_gamma = 1.0;
    assert(omega_gamma > 0.0 && omega_gamma <= 1.0);

    // Limits of the adaptive loop.
    const double dt_min = delta_t / 64.0;
    const double dt_max = 8.0 * delta_t;
    const unsigned int max_it = 10;

    // Time-stepping loop.
    while (time < T - 1e-10 * T) {
        double time_error_estimate = 0.0;
        double space_error_estimate = 0.0;
        double left_bound = 0.0;
        double right_bound = 0.0;
        size_t cg_iterations = 0;

        for (unsigned int it = 0;; ++it) {
            delta_t = std::min(delta_t, T - time);
            time += delta_t;

            assemble();
            cg_iterations = solve_linear_system();
            solution = solution_owned;

            const double eta_n_2 = compute_eta_squared();
            const double epsilon_n_2 = compute_epsilon_squared();
            const double gamma_n_2 = compute_gamma_squared();

            time_error_estimate = 0.5 * omega_epsilon * epsilon_n_2 + omega_gamma * gamma_n_2;
            space_error_estimate = omega_eta * eta_n_2 + 0.5 * omega_epsilon * epsilon_n_2;

            const double grad_norm_squared = compute_grad_norm_squared();
            left_bound = std::pow((1.0 - alpha) * tolerance, 2) * grad_norm_squared;
            right_bound = std::pow((1.0 + alpha) * tolerance, 2) * grad_norm_squared;

            const bool may_retry = it + 1 < max_it;

            // Time error too large: halve the step and repeat.
            if (may_retry && time_error_estimate > right_bound && delta_t > dt_min) {
                time -= delta_t;
                delta_t = std::max(0.5 * delta_t, dt_min);
                continue;
            }

            // Space error too large: refine and repeat.
            if (may_retry && space_error_estimate > right_bound) {
                time -= delta_t;
                adapt_mesh(0.5, 0.0);
                if (timestep_number == 0) {
                    // On the first step use the exact initial condition on the new mesh.
                    VectorTools::interpolate(dof_handler, FunctionU0(), solution_owned);
                    constraints.distribute(solution_owned);
                    solution_old = solution_owned;
                }
                continue;
            }

            break;  // step accepted
        }

        ++timestep_number;
        output();

        pcout << "Timestep " << std::setw(3) << timestep_number << " | time = " << std::scientific << time
              << " | dt = " << delta_t << " | cells = " << mesh.n_global_active_cells()
              << " | CG = " << cg_iterations << " | err_t = " << time_error_estimate
              << " | err_h = " << space_error_estimate << std::endl;

        solution_old = solution;

        // Changes that apply from the next step on.
        if (time_error_estimate < left_bound) {
            delta_t = std::min(2.0 * delta_t, dt_max);
        }
        if (space_error_estimate < left_bound && time < T - 1e-10 * T) {
            adapt_mesh(0.0, 0.1);
        }
    }
}