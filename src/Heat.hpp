#ifndef HEAT_HPP
#define HEAT_HPP

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#include <fstream>
#include <iostream>

using namespace dealii;

/**
 * Class managing the differential problem.
 */
class Heat {
   public:
    // Physical dimension (1D, 2D, 3D)
    static constexpr unsigned int dim = 2;

    // Initial condition.
    class FunctionU0 : public Function<dim> {
       public:
        // Constructor.
        FunctionU0() = default;

        // Evaluation of the function.
        virtual double value(const Point<dim> &p, const unsigned int /*component*/ = 0) const override {
            double s = 1.0;
            for (size_t i{0}; i < dim; i++) {
                s *= p[i] * (1.0 - p[i]);
            }
            return s;
        }
    };

    // Constructor.
    Heat(const std::string &mesh_file_name_, const std::string &output_directory_name_, const unsigned int &r_,
         const double &T_, const double &theta_, const double &delta_t_, const double &mu_,
         const std::function<double(const Point<dim> &, const double &)> &f_, const double &alpha_,
         const double &tolerance_, const double &omega_eta_, const double &omega_epsilon_, const double &omega_gamma_)
        : mesh_file_name(mesh_file_name_),
          output_directory_name(output_directory_name_),
          r(r_),
          T(T_),
          theta(theta_),
          delta_t(delta_t_),
          mu(mu_),
          f(f_),
          alpha(alpha_),
          tolerance(tolerance_),
          omega_eta(omega_eta_),
          omega_epsilon(omega_epsilon_),
          omega_gamma(omega_gamma_) {}

    // Run the time-dependent simulation.
    void run();

   protected:
    // Space component of the error estimator
    double compute_eta_squared() const;

    // Time component (gradient-related) of the error estimator
    double compute_epsilon_squared() const;

    // Time component (forcing term-related) of the error estimator
    double compute_gamma_squared() const;

    // Computes common term in left-bound and right-bound
    double compute_grad_norm_squared() const;

    // Initialization.
    void setup();

    // System assembly.
    void assemble();

    // System solution.
    size_t solve_linear_system();

    // Output.
    void output() const;

    // Name of the mesh.
    const std::string mesh_file_name;

    // Directory where the output files are written.
    const std::string output_directory_name;

    // Polynomial degree.
    const unsigned int r;

    // Final time.
    const double T;

    // Theta parameter for the theta method.
    const double theta;

    // Time step.
    double delta_t;

    // Current time.
    double time = 0.0;

    // Current timestep number.
    unsigned int timestep_number = 0;

    // Diffusion coefficient.
    const double mu;

    // Forcing term.
    std::function<double(const Point<dim> &, const double &)> f;

    // Half-width of the error acceptance interval, defined in (4.2).
    const double alpha;

    // Relative error tolerance, defined in (4.2).
    const double tolerance;

    // Weights of the error estimators in the adaptive algorithm.
    const double omega_eta;
    const double omega_epsilon;
    const double omega_gamma;

    // Triangulation.
    Triangulation<dim> mesh;

    // Finite element space.
    std::unique_ptr<FiniteElement<dim>> fe;

    // Quadrature formula.
    std::unique_ptr<Quadrature<dim>> quadrature;

    // DoF handler.
    DoFHandler<dim> dof_handler;

    // Sparsity pattern of the system matrix.
    SparsityPattern sparsity_pattern;

    // System matrix.
    SparseMatrix<double> system_matrix;

    // System right-hand side.
    Vector<double> system_rhs;

    // System solution.
    Vector<double> solution;

    // Solution at the previous time step u_h^{n-1}.
    Vector<double> solution_old;
};

#endif