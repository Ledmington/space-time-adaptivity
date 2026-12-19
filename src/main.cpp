#include "Heat.hpp"

#include <cstdlib>
#include <string_view>

void print_usage(std::ostream &out, const char *program_name) {
    out << "Usage: " << program_name << " -i <mesh_file.msh> [options]\n"
        << "\n"
        << "Options:\n"
        << " -i, --input <file>            Mesh file to read (required)\n"
        << " -o, --output <directory>      Directory where to place the output "
           "files\n"
        << "                                (created if missing, default: "
           "output)\n"
        << "     --degree <int>            Polynomial degree r >= 1 (default: "
           "1)\n"
        << " -T, --end-time <real>         Final time, > 0 (default: 1.0)\n"
        << "     --theta <real>            Theta-method parameter in [0, 1] "
           "(default: 1.0)\n"
        << "     --delta-t <real>          Time step, > 0 (default: 0.0025)\n"
        << " -a, --pulse-sharpness <real>  Forcing term: sharpness of the time "
           "pulses "
           "(default: 5.0)\n"
        << " -N, --pulse-frequency <int>   Forcing term: pulses per unit time, "
           ">= "
           "0 "
           "(default: 5)\n"
        << "     --sigma <real>            Forcing term: gaussian width, > 0 "
           "(default: 0.1)\n"
        << "     --mu <real>               Diffusion coefficient, > 0 "
           "(default: 0.1)\n"
        << " -h, --help                    Show this help message and exit\n"
        << "\n";
}

int main(int argc, char *argv[]) {
    constexpr unsigned int dim = Heat::dim;

    Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv);

    // Only rank 0 prints messages, to avoid one copy per process.
    const bool is_root = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;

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
        } else if (arg == "--degree") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            degree = std::strtol(argv[++i], nullptr, 10);
        } else if (arg == "-T" || arg == "--end-time") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            T = std::strtod(argv[++i], nullptr);
        } else if (arg == "--theta") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            theta = std::strtod(argv[++i], nullptr);
        } else if (arg == "--delta-t") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            delta_t = std::strtod(argv[++i], nullptr);
        } else if (arg == "-a" || arg == "--pulse-sharpness") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            a = std::strtod(argv[++i], nullptr);
        } else if (arg == "-N" || arg == "--pulse-frequency") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            N = std::strtol(argv[++i], nullptr, 10);
        } else if (arg == "--sigma") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            sigma = std::strtod(argv[++i], nullptr);
        } else if (arg == "--mu") {
            if (i + 1 >= argc) {
                if (is_root) {
                    std::cerr << "Error: option " << arg
                              << " requires an argument.\n\n";
                    print_usage(std::cerr, argv[0]);
                }
                return 1;
            }
            mu = std::strtod(argv[++i], nullptr);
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

    if (degree < 1) {
        if (is_root) {
            std::cerr << "Error: --degree must be >= 1.\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }
    if (T <= 0.0) {
        if (is_root) {
            std::cerr << "Error: --end-time must be > 0.\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }
    if (theta < 0.0 || theta > 1.0) {
        if (is_root) {
            std::cerr << "Error: --theta must be in [0, 1].\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }
    if (delta_t <= 0.0) {
        if (is_root) {
            std::cerr << "Error: --delta-t must be > 0.\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }
    if (!std::isfinite(a)) {
        if (is_root) {
            std::cerr << "Error: --pulse-sharpness must be finite.\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }
    if (N < 0) {
        if (is_root) {
            std::cerr << "Error: --pulse-frequency must be >= 0.\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }
    if (sigma <= 0.0) {
        if (is_root) {
            std::cerr << "Error: --sigma must be > 0.\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }
    if (mu <= 0.0) {
        if (is_root) {
            std::cerr << "Error: --mu must be > 0.\n\n";
            print_usage(std::cerr, argv[0]);
        }
        return 1;
    }

    if (is_root) {
        std::filesystem::create_directories(output_directory_name);
    }
    MPI_Barrier(MPI_COMM_WORLD);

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