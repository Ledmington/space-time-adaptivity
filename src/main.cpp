#include "Heat.hpp"

#include <string_view>

void print_usage(std::ostream &out, const char *program_name) {
    out << "Usage: " << program_name << " -i <mesh_file.msh> [-o <directory>]\n"
        << "\n"
        << "Options:\n"
        << "  -i, --input <file>        Mesh file to read (required)\n"
        << "  -o, --output <directory>  Directory where to place the output "
           "files\n"
        << "                            (created if missing, default: output)\n"
        << "  -h, --help                Show this help message and exit\n";
}

int main(int argc, char *argv[]) {
    constexpr unsigned int dim = Heat::dim;

    Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv);

    // Only rank 0 prints messages, to avoid one copy per process.
    const bool is_root = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;

    std::string mesh_file_name;
    std::string output_directory_name = "output";

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            if (is_root) {
                print_usage(std::cout, argv[0]);
            }
            return 0;
        } else if (arg == "-i" || arg == "--input") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            mesh_file_name = argv[++i];
        } else if (arg == "-o" || arg == "--output") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            output_directory_name = argv[++i];
        } else {
            if (is_root) {
                std::cerr << "Error: unknown option '" << arg << "'.\n\n";
                print_usage(std::cerr, argv[0]);
            }
            return 1;
        }
    }

    if (mesh_file_name.empty()) {
        if (is_root) {
            std::cerr << "Error: no mesh file name provided.\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }

    if (is_root) {
        std::filesystem::create_directories(output_directory_name);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    const unsigned int degree = 1;
    const double T = 1.0;
    const double theta = 0.0;
    const double delta_t = 0.0025;
    const double a = 5.0;
    const unsigned int N = 5;
    const double sigma = 0.1;
    const double mu = 0.1;

    Triangulation<dim> mesh_serial;
    {
        GridIn<dim> grid_in;
        grid_in.attach_triangulation(mesh_serial);
        std::ifstream mesh_file(mesh_file_name);
        grid_in.read_msh(mesh_file);
    }
    const BoundingBox<dim, double> domain_bounding_box =
        GridTools::compute_bounding_box(mesh_serial);
    // Center the gaussian of the forcing term at the center of the domain
    const Point<dim> x0 = domain_bounding_box.center();

    const double min_cell_size = GridTools::minimal_cell_diameter(mesh_serial);
    {
        if (theta < 0.5 && delta_t >= (2.0 * min_cell_size * min_cell_size) /
                                          ((1.0 - 2.0 * theta) * mu)) {
            std::cout << "===============================================\n";
            std::cout
                << " WARNING: Your chosen values of theta, delta_t, mu and h "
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
    std::cout << " domain         : ("
              << domain_bounding_box.get_boundary_points().first << ") - ("
              << domain_bounding_box.get_boundary_points().second << ")\n";
    std::cout << "===============================================\n";

    // Time forcing component
    const auto g = [a, N](const double &t) {
        return std::exp(-a * std::cos(2.0 * N * M_PI * t)) / std::exp(a);
    };
    // Space forcing component
    const auto h = [&x0, sigma](const Point<dim> &x) {
        return std::exp(-(x - x0).norm_square() / std::pow(sigma, 2));
    };
    // Complete forcing component
    const auto f = [&g, &h](const Point<dim> &x, const double &t) {
        return g(t) * h(x);
    };

    Heat problem(mesh_file_name, output_directory_name, degree, T, theta,
                 delta_t, mu, f);

    problem.run();

    return 0;
}