#ifndef HEAT_HPP
#define HEAT_HPP

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/tria_base.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#include <fstream>
#include <iostream>

using namespace dealii;

/**
 * Class managing the differential problem. The mesh-specific parts (mesh, finite element, remeshing) are left to the
 * subclasses HeatSimplex and HeatQuad.
 */
class Heat {
   public:
    // Physical dimension (1D, 2D, 3D)
    static constexpr unsigned int dim = 2;

    // Initial condition.
    // Initial condition adapter from a user-provided callable to dealii::Function.
    class FunctionU0 : public Function<dim> {
       public:
        explicit FunctionU0(const std::function<double(const Point<dim> &)> &u0_) : u0(u0_) {}

        virtual double value(const Point<dim> &p, const unsigned int /*component*/ = 0) const override {
            return u0(p);
        }

       private:
        const std::function<double(const Point<dim> &)> &u0;
    };

    // Constructor.
    Heat(const std::string &mesh_file_name_, const std::string &output_directory_name_, const unsigned int &r_,
         const double &T_, const double &theta_, const double &delta_t_, const double &mu_,
         const std::function<double(const Point<dim> &, const double &)> &f_,
         const std::function<double(const Point<dim> &)> &u0_, const double &alpha_, const double &tolerance_,
         const double &omega_eta_, const double &omega_epsilon_, const double &omega_gamma_)
        : mesh_file_name(mesh_file_name_),
          output_directory_name(output_directory_name_),
          r(r_),
          T(T_),
          theta(theta_),
          delta_t(delta_t_),
          mu(mu_),
          f(f_),
          u0(u0_),
          alpha(alpha_),
          tolerance(tolerance_),
          omega_eta(omega_eta_),
          omega_epsilon(omega_epsilon_),
          omega_gamma(omega_gamma_),
          mpi_size(Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD)),
          mpi_rank(Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)) {}

    // Run the time-dependent simulation.
    void run();

   protected:
    // Builds the initial mesh from mesh_file_name.
    virtual void create_mesh() = 0;

    // Builds fe, quadrature, face_quadrature and mapping.
    virtual void create_fe() = 0;

    // Adapts the mesh to the cellwise space error indicators (lower and upper are the bounds on their sum), then
    // calls setup_system() and moves solution_old onto the new mesh. Returns false if the mesh cannot change.
    virtual bool remesh(const Vector<double> &indicators, const double &lower, const double &upper, bool allow_refine, bool allow_coarsen) = 0;

    // Space component of the error estimator, also stored cellwise in eta_cells.
    double compute_eta_squared(Vector<double> &eta_cells) const;

    // Time component (gradient-related) of the error estimator, also stored cellwise in epsilon_cells.
    double compute_epsilon_squared(Vector<double> &epsilon_cells) const;

    // Time component (forcing term-related) of the error estimator
    double compute_gamma_squared() const;

    // Computes common term in left-bound and right-bound
    double compute_grad_norm_squared() const;

    // Initialization.
    void setup();

    // Constraints, matrix and vectors for the DoFs currently distributed on dof_handler.
    void setup_system();

    // System assembly.
    void assemble();

    // System solution.
    size_t solve_linear_system();

    // Output.
    void output();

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

    // Initial condition.
    std::function<double(const Point<dim> &)> u0;

    // Relative error tolerance, defined in (4.2).
    const double tolerance;

    // Safeguards for initial step bugs
    static constexpr double grad_norm_floor = 1e-6;
    static constexpr double dt_min = 1e-6;
    static constexpr double dt_max = 0.02;
    static constexpr unsigned int max_sub_iters = 10;
    static constexpr unsigned int min_level = 0;
    static constexpr unsigned int max_level = 8;
    static constexpr types::global_dof_index max_dofs = 50000;

    // Weights of the error estimators in the adaptive algorithm.
    const double omega_eta;
    const double omega_epsilon;
    const double omega_gamma;

    // Number of MPI processes.
    const unsigned int mpi_size;

    // Rank of the current MPI process.
    const unsigned int mpi_rank;

    // Triangulation.
    std::unique_ptr<parallel::TriangulationBase<dim>> mesh;

    // Finite element space.
    std::unique_ptr<FiniteElement<dim>> fe;

    // Quadrature formula.
    std::unique_ptr<Quadrature<dim>> quadrature;

    // Quadrature formula on the faces, for the Kelly estimator.
    std::unique_ptr<Quadrature<dim - 1>> face_quadrature;

    // Mapping from the reference cell.
    std::unique_ptr<Mapping<dim>> mapping;

    // DoF handler (a pointer, so that a remesh can swap in a new one).
    std::unique_ptr<DoFHandler<dim>> dof_handler;

    // Hanging node constraints (empty without local refinement).
    AffineConstraints<double> constraints;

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

    // (time, .pvtu file) of every output so far, for the .pvd file.
    std::vector<std::pair<double, std::string>> pvd_records;
};

/**
 * Triangles from any mesh file, refined and coarsened only globally: the whole mesh is rebuilt from the file mesh
 * refined `level` times. Every process stores the whole mesh (parallel::shared::Triangulation) and owns a part of it.
 */
class HeatSimplex : public Heat {
   public:
    using Heat::Heat;

   protected:
    void create_mesh() override;
    void create_fe() override;
    bool remesh(const Vector<double> &indicators, const double &lower, const double &upper, bool allow_refine,
                bool allow_coarsen) override;
    // The file mesh refined globally `level` times, partitioned among the processes.
    std::unique_ptr<parallel::TriangulationBase<dim>> build_mesh(const unsigned int &level) const;

    // Mesh read from the file (refinement level 0).
    Triangulation<dim> mesh_coarse;

    // Current number of global refinements of mesh_coarse.
    unsigned int level = 0;
};

/**
 * Quadrilaterals with local refinement and coarsening (hanging nodes), distributed with p4est through
 * parallel::distributed::Triangulation.
 */
class HeatQuad : public Heat {
   public:
    using Heat::Heat;

   protected:
    void create_mesh() override;
    void create_fe() override;
    bool remesh(const Vector<double> &indicators, const double &lower, const double &upper, bool allow_refine,
                bool allow_coarsen) override;
};

#endif