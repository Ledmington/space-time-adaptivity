#include "Heat.hpp"

#include <deal.II/numerics/error_estimator.h>

#include <chrono>

void Heat::setup() {
    std::cout << "===============================================" << std::endl;

    // Create the mesh.
    {
        std::cout << "Initializing the mesh" << std::endl;

        GridIn<dim> grid_in;
        grid_in.attach_triangulation(mesh);

        std::ifstream mesh_file(mesh_file_name);
        grid_in.read_msh(mesh_file);

        std::cout << "  Number of elements = " << mesh.n_active_cells() << std::endl;
    }

    std::cout << "-----------------------------------------------" << std::endl;

    // Initialize the finite element space.
    {
        std::cout << "Initializing the finite element space" << std::endl;

        fe = std::make_unique<FE_SimplexP<dim>>(r);

        std::cout << "  Degree                     = " << fe->degree << std::endl;
        std::cout << "  DoFs per cell              = " << fe->dofs_per_cell << std::endl;

        quadrature = std::make_unique<QGaussSimplex<dim>>(r + 1);

        std::cout << "  Quadrature points per cell = " << quadrature->size() << std::endl;
    }

    std::cout << "-----------------------------------------------" << std::endl;

    // Initialize the DoF handler.
    {
        std::cout << "Initializing the DoF handler" << std::endl;

        dof_handler.reinit(mesh);
        dof_handler.distribute_dofs(*fe);

        std::cout << "  Number of DoFs = " << dof_handler.n_dofs() << std::endl;
    }

    std::cout << "-----------------------------------------------" << std::endl;

    // Initialize the linear system.
    {
        std::cout << "Initializing the linear system" << std::endl;

        std::cout << "  Initializing the sparsity pattern" << std::endl;
        DynamicSparsityPattern dsp(dof_handler.n_dofs());
        DoFTools::make_sparsity_pattern(dof_handler, dsp);
        sparsity_pattern.copy_from(dsp);

        std::cout << "  Initializing the system matrix" << std::endl;
        system_matrix.reinit(sparsity_pattern);

        std::cout << "  Initializing vectors" << std::endl;
        system_rhs.reinit(dof_handler.n_dofs());
        solution.reinit(dof_handler.n_dofs());
        solution_old.reinit(dof_handler.n_dofs());
    }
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

        system_matrix.add(dof_indices, cell_matrix);
        system_rhs.add(dof_indices, cell_rhs);
    }

    // Homogeneous Neumann boundary conditions: we do nothing.
}

// Returns the number of solver iterations
size_t Heat::solve_linear_system() {
    PreconditionSSOR<SparseMatrix<double>> preconditioner;
    preconditioner.initialize(system_matrix, /* omega = */ 1.0);

    ReductionControl solver_control(/* maxiter = */ 10000,
                                    /* tolerance = */ 1.0e-16,
                                    /* reduce = */ 1.0e-6);

    SolverCG<Vector<double>> solver(solver_control);

    solver.solve(system_matrix, solution, system_rhs, preconditioner);

    return solver_control.last_step();
}

void Heat::output() const {
    DataOut<dim> data_out;

    data_out.add_data_vector(dof_handler, solution, "solution");

    data_out.build_patches();

    const std::filesystem::path mesh_path(mesh_file_name);
    const std::string output_file_name = "output-" + mesh_path.stem().string();

    // Pad the timestep index with zeros so that all files have the same width.
    const unsigned int n_timesteps = static_cast<unsigned int>(std::ceil(T / delta_t));
    const unsigned int n_digits = Utilities::needed_digits(n_timesteps);

    const std::filesystem::path output_path =
        std::filesystem::path(output_directory_name) /
        (output_file_name + "_" + Utilities::int_to_string(timestep_number, n_digits) + ".vtu");

    std::ofstream output_file(output_path);
    data_out.write_vtu(output_file);
}

double Heat::compute_eta_squared() const {
    // Edge term: kelly[K]^2 = 1/2 sum_l |l|^2 J_l^2
    Vector<float> kelly(mesh.n_active_cells());
    const std::map<types::boundary_id, const Function<dim> *> no_neumann;  // boundary edges: J = 0, as in (2.10)
    KellyErrorEstimator<dim>::estimate(
        MappingFE<dim>(FE_SimplexP<dim>(1)), dof_handler, QGaussSimplex<dim - 1>(fe->degree + 1), no_neumann, solution,
        kelly, ComponentMask(), nullptr, numbers::invalid_unsigned_int, numbers::invalid_subdomain_id,
        numbers::invalid_material_id, KellyErrorEstimator<dim>::Strategy::face_diameter_over_twice_max_degree);

    FEValues<dim> fe_values(*fe, *quadrature, update_values | update_quadrature_points | update_JxW_values);
    const unsigned int n_q = quadrature->size();
    std::vector<double> u_old(n_q);
    std::vector<double> u_new(n_q);

    double eta2 = 0.0;
    for (const auto &cell : dof_handler.active_cell_iterators()) {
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
        eta2 += delta_t * (r_K * r_K + edge * edge);
    }
    return eta2;
}

double Heat::compute_epsilon_squared() const {
    FEValues<dim> fe_values(*fe, *quadrature, update_gradients | update_JxW_values);
    const unsigned int n_q = quadrature->size();
    std::vector<Tensor<1, dim>> grad_u_old(n_q);
    std::vector<Tensor<1, dim>> grad_u_new(n_q);

    double epsilon2 = 0.0;
    for (const auto &cell : dof_handler.active_cell_iterators()) {
        fe_values.reinit(cell);
        fe_values.get_function_gradients(solution, grad_u_new);
        fe_values.get_function_gradients(solution_old, grad_u_old);

        for (unsigned int q = 0; q < n_q; ++q) {
            const Tensor<1, dim> delta_grad = grad_u_new[q] - grad_u_old[q];
            epsilon2 += delta_t * (delta_grad * delta_grad) * fe_values.JxW(q);
        }
    }
    return epsilon2;
}

double Heat::compute_gamma_squared() const {
    FEValues<dim> fe_values(*fe, *quadrature, update_quadrature_points | update_JxW_values);
    const unsigned int n_q = quadrature->size();

    double gamma2 = 0.0;
    for (const auto &cell : dof_handler.active_cell_iterators()) {
        fe_values.reinit(cell);

        for (unsigned int q = 0; q < n_q; ++q) {
            const Point<dim> &x = fe_values.quadrature_point(q);
            const double delta_f = f(x, time - delta_t) - f(x, time);
            // Trapezoidal rule in time: the term at t^n is 0
            gamma2 += 0.5 * delta_t * delta_f * delta_f * fe_values.JxW(q);
        }
    }
    return gamma2;
}

// int_{t^{n-1}}^{t^n} ||grad u_{h tau}(., t)||^2_{0,Omega} dt, exact (integrand is quadratic in t)
double Heat::compute_grad_norm_squared() const {
    FEValues<dim> fe_values(*fe, *quadrature, update_gradients | update_JxW_values);
    const unsigned int n_q = quadrature->size();
    std::vector<Tensor<1, dim>> grad_u_old(n_q);
    std::vector<Tensor<1, dim>> grad_u_new(n_q);

    double integral = 0.0;
    for (const auto &cell : dof_handler.active_cell_iterators()) {
        fe_values.reinit(cell);
        fe_values.get_function_gradients(solution, grad_u_new);
        fe_values.get_function_gradients(solution_old, grad_u_old);

        for (unsigned int q = 0; q < n_q; ++q) {
            const Tensor<1, dim> &a = grad_u_old[q];
            const Tensor<1, dim> &b = grad_u_new[q];
            integral += delta_t / 3.0 * (a * a + a * b + b * b) * fe_values.JxW(q);
        }
    }
    return integral;
}

void Heat::run() {
    // Setup initial conditions.
    {
        setup();

        VectorTools::interpolate(dof_handler, FunctionU0(), solution);
        solution_old = solution;

        time = 0.0;
        timestep_number = 0;

        // Output initial condition.
        output();
    }

    std::cout << "===============================================" << std::endl;

    // Discretional parameters defined in (4.2)
    const double alpha = 0.5;
    assert(alpha > 0.0 && alpha < 1.0);
    const double tolerance = 1e-6;
    assert(tolerance > 0.0);

    // Adaptive algorithm weights
    const double omega_eta = 1.0;
    assert(omega_eta > 0.0 && omega_eta <= 1.0);
    const double omega_epsilon = 1.0;
    assert(omega_epsilon > 0.0 && omega_epsilon <= 1.0);
    const double omega_gamma = 1.0;
    assert(omega_gamma > 0.0 && omega_gamma <= 1.0);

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
        const double eta_n_2 = compute_eta_squared();
        
        // Compute (epsilon^n)^2
        const double epsilon_n_2 = compute_epsilon_squared();
        
        // Compute (gamma^n)^2
        const double gamma_n_2 = compute_gamma_squared();

        std::cout << " | " << std::scientific << eta_n_2 << " | " << std::scientific << epsilon_n_2 << " | "
                  << std::scientific << gamma_n_2 << " | \n";

        const double time_error_estimate = 0.5 * omega_epsilon * epsilon_n_2 + omega_gamma * gamma_n_2;
        const double space_error_estimate = omega_eta * eta_n_2 + 0.5 * omega_epsilon * epsilon_n_2;

        // Compute left-bound (lower-bound) and right-bound (upper-bound)
        const double grad_norm_squared = compute_grad_norm_squared();
        const double left_bound = (1.0 - alpha) * (1.0 - alpha) * tolerance * tolerance * grad_norm_squared;
        const double right_bound = (1.0 + alpha) * (1.0 + alpha) * tolerance * tolerance * grad_norm_squared;

        if (time_error_estimate < left_bound || time_error_estimate > right_bound ||
            space_error_estimate < left_bound || space_error_estimate > right_bound) {
            time -= delta_t;  // reject: back to t^{n-1}; u_h^{n-1} is still in solution_old

            if (time_error_estimate < left_bound) {
                delta_t *= 2.0;
                std::cout << "Doubling the time step to " << delta_t << "\n";
            } else if (time_error_estimate > right_bound) {
                delta_t /= 2.0;
                std::cout << "Halving the time step to " << delta_t << "\n";
            } else {
                // remesh (coarser/finer), TODO
                std::cout << "REMESH!\n";
            }
            continue;
        }

        solution_old = solution;

        ++timestep_number;

        start = std::chrono::high_resolution_clock::now();
        output();
        const double output_time = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                           std::chrono::high_resolution_clock::now() - start)
                                                           .count()) /
                                   1'000'000'000.0;

        std::cout << "Timestep " << std::setw(3) << timestep_number << " | time = " << std::setw(5) << std::fixed
                  << std::setprecision(3) << time << " | " << std::setw(2) << cg_iterations
                  << " CG iterations | Assemble: " << assemble_time << "s | Solve: " << solve_time
                  << "s | Output: " << output_time << "s\n";
    }
}