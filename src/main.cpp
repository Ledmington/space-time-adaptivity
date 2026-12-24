#include "Heat.hpp"

#include <deal.II/base/mpi.h>

#include <cstdlib>
#include <string_view>

void print_usage(std::ostream &out, const char *program_name) {
    out << "Usage: " << program_name << " -i <mesh_file.msh> [options]\n"
        << "\n"
        << "A mesh of triangles is refined and coarsened globally; a mesh of quadrilaterals locally, with p4est.\n"
        << "\n"
        << "Options:\n"
        << " -i, --input <file>            Mesh file to read, all triangles or all quadrilaterals (required)\n"
        << " -o, --output <directory>      Directory where to place the output files\n"
        << "                                (created if missing, default: output)\n"
        << "     --degree <int>            Polynomial degree r >= 1 (default: 1)\n"
        << " -T, --end-time <real>         Final time, > 0 (default: 1.0)\n"
        << "     --theta <real>            Theta-method parameter in [0, 1] (default: 1.0)\n"
        << "     --delta-t <real>          Time step, > 0 (default: 0.0025)\n"
        << " -a, --pulse-sharpness <real>  Forcing term: sharpness of the time pulses (default: 5.0)\n"
        << " -N, --pulse-frequency <int>   Forcing term: pulses per unit time, >= 0 (default: 5)\n"
        << "     --sigma <real>            Forcing term: gaussian width, > 0 (default: 0.1)\n"
        << "     --mu <real>               Diffusion coefficient, > 0 (default: 0.1)\n"
        << "     --alpha <real>            Adaptivity: width of the error acceptance interval, in (0, 1) (default: "
           "0.5)\n"
        << "     --tolerance <real>        Adaptivity: relative error tolerance, > 0 (default: 1e-3)\n"
        << "     --omega-eta <real>        Adaptivity: weight of the space error eta, in (0, 1] (default: 1.0)\n"
        << "     --omega-epsilon <real>    Adaptivity: weight of the time error epsilon, in (0, 1] (default: 1.0)\n"
        << "     --omega-gamma <real>      Adaptivity: weight of the forcing term error gamma, in (0, 1] (default: "
           "1.0)\n"
        << " -h, --help                    Show this help message and exit\n"
        << "\n";
}

int main(int argc, char *argv[]) {
    Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv);

    // Only rank 0 prints messages, to avoid one copy per process.
    if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) != 0) {
        std::cout.setstate(std::ios::failbit);
    }

    constexpr unsigned int dim = Heat::dim;

    std::string mesh_file_name;
    std::string output_directory_name = "output";

    int degree = 1;
    double T = 1.0;
    double theta = 1.0;
    double delta_t = 0.0025;
    double a = 5.0;
    int N = 5;
    double sigma = 0.1;
    double mu = 0.1;
    double alpha = 0.5;
    double tolerance = 0.1;
    double omega_eta = 1.0;
    double omega_epsilon = 1.0;
    double omega_gamma = 1.0;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            print_usage(std::cout, argv[0]);
            return 0;
        } else if (arg == "-i" || arg == "--input") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            mesh_file_name = argv[++i];
        } else if (arg == "-o" || arg == "--output") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            output_directory_name = argv[++i];
        } else if (arg == "--degree") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            degree = std::strtol(argv[++i], nullptr, 10);
        } else if (arg == "-T" || arg == "--end-time") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            T = std::strtod(argv[++i], nullptr);
        } else if (arg == "--theta") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            theta = std::strtod(argv[++i], nullptr);
        } else if (arg == "--delta-t") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            delta_t = std::strtod(argv[++i], nullptr);
        } else if (arg == "-a" || arg == "--pulse-sharpness") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            a = std::strtod(argv[++i], nullptr);
        } else if (arg == "-N" || arg == "--pulse-frequency") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            N = std::strtol(argv[++i], nullptr, 10);
        } else if (arg == "--sigma") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            sigma = std::strtod(argv[++i], nullptr);
        } else if (arg == "--mu") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            mu = std::strtod(argv[++i], nullptr);
        } else if (arg == "--alpha") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            alpha = std::strtod(argv[++i], nullptr);
        } else if (arg == "--tolerance") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            tolerance = std::strtod(argv[++i], nullptr);
        } else if (arg == "--omega-eta") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            omega_eta = std::strtod(argv[++i], nullptr);
        } else if (arg == "--omega-epsilon") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            omega_epsilon = std::strtod(argv[++i], nullptr);
        } else if (arg == "--omega-gamma") {
            if (i + 1 >= argc) {
                std::cerr << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(std::cerr, argv[0]);
                return 1;
            }
            omega_gamma = std::strtod(argv[++i], nullptr);
        } else {
            std::cerr << "Error: unknown option '" << arg << "'.\n\n";
            print_usage(std::cerr, argv[0]);
            return 1;
        }
    }

    if (mesh_file_name.empty()) {
        std::cerr << "Error: no mesh file name provided.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }

    if (degree < 1) {
        std::cerr << "Error: --degree must be >= 1.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (T <= 0.0) {
        std::cerr << "Error: --end-time must be > 0.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (theta < 0.0 || theta > 1.0) {
        std::cerr << "Error: --theta must be in [0, 1].\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (delta_t <= 0.0) {
        std::cerr << "Error: --delta-t must be > 0.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (!std::isfinite(a)) {
        std::cerr << "Error: --pulse-sharpness must be finite.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (N < 0) {
        std::cerr << "Error: --pulse-frequency must be >= 0.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (sigma <= 0.0) {
        std::cerr << "Error: --sigma must be > 0.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (mu <= 0.0) {
        std::cerr << "Error: --mu must be > 0.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (alpha <= 0.0 || alpha >= 1.0) {
        std::cerr << "Error: --alpha must be in (0, 1).\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (tolerance <= 0.0) {
        std::cerr << "Error: --tolerance must be > 0.\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (omega_eta <= 0.0 || omega_eta > 1.0) {
        std::cerr << "Error: --omega-eta must be in (0, 1].\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (omega_epsilon <= 0.0 || omega_epsilon > 1.0) {
        std::cerr << "Error: --omega-epsilon must be in (0, 1].\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }
    if (omega_gamma <= 0.0 || omega_gamma > 1.0) {
        std::cerr << "Error: --omega-gamma must be in (0, 1].\n\n";
        print_usage(std::cerr, argv[0]);
        return 1;
    }

    std::filesystem::create_directories(output_directory_name);

    Triangulation<dim> mesh_serial;
    {
        GridIn<dim> grid_in;
        grid_in.attach_triangulation(mesh_serial);
        std::ifstream mesh_file(mesh_file_name);
        grid_in.read_msh(mesh_file);
    }
    const BoundingBox<dim, double> domain_bounding_box = GridTools::compute_bounding_box(mesh_serial);
    // Center the gaussian of the forcing term at the center of the domain
    const Point<dim> x0 = domain_bounding_box.center();

    const double min_cell_size = GridTools::minimal_cell_diameter(mesh_serial);
    {
        if (theta < 0.5 && delta_t >= (2.0 * min_cell_size * min_cell_size) / ((1.0 - 2.0 * theta) * mu)) {
            std::cout << "===============================================\n";
            std::cout << " WARNING: Your chosen values of theta, delta_t, mu and h "
                         "produce an unstable method!!!\n";
            std::cout << "===============================================\n";
        }
    }

    std::cout << "===============================================\n";
    std::cout << "Mesh file       : '" << mesh_file_name << "'\n";
    std::cout << "Output directory: '" << output_directory_name << "'\n";
    std::cout << " r              : " << degree << "\n";
    std::cout << " T              : " << T << "\n";
    std::cout << " theta          : " << theta << "\n";
    std::cout << " delta_t        : " << delta_t << "\n";
    std::cout << " a              : " << a << "\n";
    std::cout << " N              : " << N << "\n";
    std::cout << " sigma          : " << sigma << "\n";
    std::cout << " mu             : " << mu << "\n";
    std::cout << " x0             : (" << x0 << ")\n";
    std::cout << " h              : " << min_cell_size << "\n";
    std::cout << " domain         : (" << domain_bounding_box.get_boundary_points().first << ") - ("
              << domain_bounding_box.get_boundary_points().second << ")\n";
    std::cout << " alpha          : " << alpha << "\n";
    std::cout << " tolerance      : " << tolerance << "\n";
    std::cout << " omega_eta      : " << omega_eta << "\n";
    std::cout << " omega_epsilon  : " << omega_epsilon << "\n";
    std::cout << " omega_gamma    : " << omega_gamma << "\n";
    std::cout << "===============================================\n";

    // Initial condition
    const auto u0 = [](const Point<dim> &x) {
        double value = 1.0;
        for (unsigned int i = 0; i < dim; ++i) {
            value *= x[i] * (1.0 - x[i]);
        }
        return value;
    };

    // Time forcing component
    const auto g = [a, N](const double &t) { return std::exp(-a * std::cos(2.0 * N * M_PI * t)) / std::exp(a); };
    // Space forcing component
    const auto h = [&x0, sigma](const Point<dim> &x) { return std::exp(-(x - x0).norm_square() / std::pow(sigma, 2)); };
    // Complete forcing component
    const auto f = [&g, &h](const Point<dim> &x, const double &t) { return g(t) * h(x); };

    std::unique_ptr<Heat> problem;
    if (mesh_serial.all_reference_cells_are_simplex()) {
        std::cout << "Triangle mesh: global refinement and coarsening\n";
        problem = std::make_unique<HeatSimplex>(mesh_file_name, output_directory_name, degree, T, theta, delta_t, mu,
                                                u0, f, alpha, tolerance, omega_eta, omega_epsilon, omega_gamma);
    } else if (mesh_serial.all_reference_cells_are_hyper_cube()) {
        std::cout << "Quadrilateral mesh: local refinement and coarsening (p4est)\n";
        problem = std::make_unique<HeatQuad>(mesh_file_name, output_directory_name, degree, T, theta, delta_t, mu, u0,
                                             f, alpha, tolerance, omega_eta, omega_epsilon, omega_gamma);
    } else {
        std::cerr << "Error: the mesh must contain only triangles or only quadrilaterals.\n";
        return 1;
    }

    problem->run();

    return 0;
}