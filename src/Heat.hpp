#ifndef HEAT_HPP
#define HEAT_HPP

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/grid_refinement.h>
#include <deal.II/distributed/solution_transfer.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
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
         const std::function<double(const Point<dim> &, const double &)> &f_)
        : mesh_file_name(mesh_file_name_),
          output_directory_name(output_directory_name_),
          r(r_),
          T(T_),
          theta(theta_),
          delta_t(delta_t_),
          mu(mu_),
          f(f_),
          mpi_size(Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD)),
          mpi_rank(Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)),
          mesh(MPI_COMM_WORLD),
          pcout(std::cout, mpi_rank == 0) {}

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

    // Initialization (mesh and finite element, called once).
    void setup();

    // DoFs, constraints, matrix and vectors (called after every mesh change).
    void setup_system();

    // Refines/coarsens the mesh using eta_per_cell and transfers solution_old.
    void adapt_mesh(const double refine_fraction, const double coarsen_fraction);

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

    // Number of MPI processes.
    const unsigned int mpi_size;

    // Rank of the current MPI process.
    const unsigned int mpi_rank;

    // Triangulation.
    parallel::distributed::Triangulation<dim> mesh;

    // Hanging node constraints.
    AffineConstraints<double> constraints;

    // Local space error indicator (squared), one entry per active cell.
    mutable Vector<float> eta_per_cell;

    // Maximum refinement level with respect to the initial mesh.
    const unsigned int max_level = 5;

    // Finite element space.
    std::unique_ptr<FiniteElement<dim>> fe;

    // Quadrature formula.
    std::unique_ptr<Quadrature<dim>> quadrature;

    // DoF handler.
    DoFHandler<dim> dof_handler;

    // System matrix.
    TrilinosWrappers::SparseMatrix system_matrix;

    // System right-hand side.
    TrilinosWrappers::MPI::Vector system_rhs;

    // System solution, without ghost elements.
    TrilinosWrappers::MPI::Vector solution_owned;

    // System solution, with ghost elements.
    TrilinosWrappers::MPI::Vector solution;

    // Solution at the previous time step u_h^{n-1}, with ghost elements.
    TrilinosWrappers::MPI::Vector solution_old;

    // Output stream for process 0.
    ConditionalOStream pcout;
};

#endif