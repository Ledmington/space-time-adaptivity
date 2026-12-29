#include "Heat.hpp"

#include <deal.II/base/mpi.h>

#include <charconv>
#include <cmath>
#include <string_view>
#include <system_error>

void print_usage(std::ostream &out, const char *program_name) {
    out << "Usage: " << program_name << " -i <mesh_file.msh> --forcing <name> [options]\n"
        << "\n"
        << "Options:\n"
        << " -i, --input <file>            Mesh file to read, all quadrilaterals (required)\n"
        << " -o, --output <directory>      Directory where to place the output files\n"
        << "                                (created if missing, default: output)\n"
        << "     --degree <int>            Polynomial degree r >= 1 (default: 1)\n"
        << " -T, --end-time <real>         Final time, > 0 (default: 1.0)\n"
        << "     --theta <real>            Theta-method parameter in [0, 1] (default: 1.0)\n"
        << "     --delta-t <real>          Time step, > 0 (default: 0.0025)\n"
        << "     --forcing <name>          Forcing term (required):\n"
        << "                                forcing_project: gaussian pulses at the center of the domain\n"
        << "                                forcing_paper: moving gaussian on the unit square, from section 5 of\n"
        << "                                Picasso 1998 (ignores -a, -N and --sigma)\n"
        << " -a, --pulse-sharpness <real>  Forcing term: sharpness of the time pulses, > 0 (default: 5.0)\n"
        << " -N, --pulse-frequency <int>   Forcing term: pulses per unit time, >= 0 (default: 5)\n"
        << "     --sigma <real>            Forcing term: gaussian width, > 0 (default: 0.1)\n"
        << "     --mu <real>               Diffusion coefficient, > 0 (default: 1.0)\n"
        << "     --alpha <real>            Adaptivity: width of the error acceptance interval, in (0, 1) (default: "
           "0.5)\n"
        << "     --tolerance <real>        Adaptivity: relative error tolerance, > 0 (default: 0.1)\n"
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
    const bool is_root = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;
    std::ostream out(is_root ? std::cout.rdbuf() : nullptr);
    std::ostream err(is_root ? std::cerr.rdbuf() : nullptr);

    constexpr unsigned int dim = Heat::dim;

    std::string mesh_file_name;
    std::string output_directory_name = "output";

    int degree = 1;
    double T = 1.0;
    double theta = 1.0;
    double delta_t = 0.0025;
    std::string forcing;
    double a = 5.0;
    int N = 5;
    double sigma = 0.1;
    double mu = 1.0;
    double alpha = 0.5;
    double tolerance = 0.1;
    double omega_eta = 1.0;
    double omega_epsilon = 1.0;
    double omega_gamma = 1.0;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];

        const auto parse_string = [&](std::string &value) {
            if (i + 1 >= argc) {
                err << "Error: option " << arg << " requires an argument.\n\n";
                print_usage(err, argv[0]);
                return false;
            }
            value = argv[++i];
            return true;
        };
        const auto parse_int = [&](int &value) {
            std::string text;
            if (!parse_string(text)) {
                return false;
            }
            const char *text_end = text.data() + text.size();
            const auto [end, error] = std::from_chars(text.data(), text_end, value);
            // The whole argument must be a number: "1.5" is an error.
            if (error != std::errc() || end != text_end) {
                err << "Error: option " << arg << " requires an integer, got '" << text << "'.\n\n";
                print_usage(err, argv[0]);
                return false;
            }
            return true;
        };
        const auto parse_double = [&](double &value) {
            std::string text;
            if (!parse_string(text)) {
                return false;
            }
            const char *text_end = text.data() + text.size();
            const auto [end, error] = std::from_chars(text.data(), text_end, value);
            // The whole argument must be a number: "0.5x" is an error.
            if (error != std::errc() || end != text_end || !std::isfinite(value)) {
                err << "Error: option " << arg << " requires a finite number, got '" << text << "'.\n\n";
                print_usage(err, argv[0]);
                return false;
            }
            return true;
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(out, argv[0]);
            return 0;
        } else if (arg == "-i" || arg == "--input") {
            if (!parse_string(mesh_file_name)) {
                return 1;
            }
        } else if (arg == "-o" || arg == "--output") {
            if (!parse_string(output_directory_name)) {
                return 1;
            }
        } else if (arg == "--degree") {
            if (!parse_int(degree)) {
                return 1;
            }
        } else if (arg == "-T" || arg == "--end-time") {
            if (!parse_double(T)) {
                return 1;
            }
        } else if (arg == "--theta") {
            if (!parse_double(theta)) {
                return 1;
            }
        } else if (arg == "--delta-t") {
            if (!parse_double(delta_t)) {
                return 1;
            }
        } else if (arg == "--forcing") {
            if (!parse_string(forcing)) {
                return 1;
            }
        } else if (arg == "-a" || arg == "--pulse-sharpness") {
            if (!parse_double(a)) {
                return 1;
            }
        } else if (arg == "-N" || arg == "--pulse-frequency") {
            if (!parse_int(N)) {
                return 1;
            }
        } else if (arg == "--sigma") {
            if (!parse_double(sigma)) {
                return 1;
            }
        } else if (arg == "--mu") {
            if (!parse_double(mu)) {
                return 1;
            }
        } else if (arg == "--alpha") {
            if (!parse_double(alpha)) {
                return 1;
            }
        } else if (arg == "--tolerance") {
            if (!parse_double(tolerance)) {
                return 1;
            }
        } else if (arg == "--omega-eta") {
            if (!parse_double(omega_eta)) {
                return 1;
            }
        } else if (arg == "--omega-epsilon") {
            if (!parse_double(omega_epsilon)) {
                return 1;
            }
        } else if (arg == "--omega-gamma") {
            if (!parse_double(omega_gamma)) {
                return 1;
            }
        } else {
            err << "Error: unknown option '" << arg << "'.\n\n";
            print_usage(err, argv[0]);
            return 1;
        }
    }

    if (mesh_file_name.empty()) {
        err << "Error: no mesh file name provided.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    std::error_code file_error;
    if (!std::filesystem::is_regular_file(mesh_file_name, file_error) || !std::ifstream(mesh_file_name)) {
        err << "Error: cannot read the mesh file '" << mesh_file_name << "'.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (output_directory_name.empty()) {
        err << "Error: --output must not be empty.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }

    if (degree < 1) {
        err << "Error: --degree must be >= 1.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (T <= 0.0) {
        err << "Error: --end-time must be > 0.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (theta < 0.0 || theta > 1.0) {
        err << "Error: --theta must be in [0, 1].\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (delta_t <= 0.0) {
        err << "Error: --delta-t must be > 0.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (forcing.empty()) {
        err << "Error: no forcing term provided.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (forcing != "forcing_project" && forcing != "forcing_paper") {
        err << "Error: --forcing must be forcing_project or forcing_paper.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (a <= 0.0) {
        err << "Error: --pulse-sharpness must be > 0.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (N < 0) {
        err << "Error: --pulse-frequency must be >= 0.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (sigma <= 0.0) {
        err << "Error: --sigma must be > 0.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (mu <= 0.0) {
        err << "Error: --mu must be > 0.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (alpha <= 0.0 || alpha >= 1.0) {
        err << "Error: --alpha must be in (0, 1).\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (tolerance <= 0.0) {
        err << "Error: --tolerance must be > 0.\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (omega_eta <= 0.0 || omega_eta > 1.0) {
        err << "Error: --omega-eta must be in (0, 1].\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (omega_epsilon <= 0.0 || omega_epsilon > 1.0) {
        err << "Error: --omega-epsilon must be in (0, 1].\n\n";
        print_usage(err, argv[0]);
        return 1;
    }
    if (omega_gamma <= 0.0 || omega_gamma > 1.0) {
        err << "Error: --omega-gamma must be in (0, 1].\n\n";
        print_usage(err, argv[0]);
        return 1;
    }

    std::filesystem::create_directories(output_directory_name, file_error);
    if (file_error) {
        err << "Error: cannot create the output directory '" << output_directory_name << "': " << file_error.message()
            << ".\n";
        return 1;
    }

    Triangulation<dim> mesh_serial;
    {
        GridIn<dim> grid_in;
        grid_in.attach_triangulation(mesh_serial);
        std::ifstream mesh_file(mesh_file_name);
        grid_in.read_msh(mesh_file);
    }
    if (!mesh_serial.all_reference_cells_are_hyper_cube()) {
        err << "Error: the mesh must contain only quadrilaterals.\n";
        return 1;
    }
    const BoundingBox<dim, double> domain_bounding_box = GridTools::compute_bounding_box(mesh_serial);
    // Center the gaussian of the forcing term at the center of the domain
    const Point<dim> x0 = domain_bounding_box.center();

    const double min_cell_size = GridTools::minimal_cell_diameter(mesh_serial);
    {
        if (theta < 0.5 && delta_t >= (2.0 * min_cell_size * min_cell_size) / ((1.0 - 2.0 * theta) * mu)) {
            out << "===============================================\n";
            out << " WARNING: Your chosen values of theta, delta_t, mu and h "
                   "produce an unstable method!!!\n";
            out << "===============================================\n";
        }
    }

    out << "===============================================\n";
    out << "Mesh file       : '" << mesh_file_name << "'\n";
    out << "Output directory: '" << output_directory_name << "'\n";
    out << " r              : " << degree << "\n";
    out << " T              : " << T << "\n";
    out << " theta          : " << theta << "\n";
    out << " delta_t        : " << delta_t << "\n";
    out << " forcing        : " << forcing << "\n";
    out << " a              : " << a << "\n";
    out << " N              : " << N << "\n";
    out << " sigma          : " << sigma << "\n";
    out << " mu             : " << mu << "\n";
    out << " x0             : (" << x0 << ")\n";
    out << " h              : " << min_cell_size << "\n";
    out << " domain         : (" << domain_bounding_box.get_boundary_points().first << ") - ("
        << domain_bounding_box.get_boundary_points().second << ")\n";
    out << " alpha          : " << alpha << "\n";
    out << " tolerance      : " << tolerance << "\n";
    out << " omega_eta      : " << omega_eta << "\n";
    out << " omega_epsilon  : " << omega_epsilon << "\n";
    out << " omega_gamma    : " << omega_gamma << "\n";
    out << "===============================================\n";

    const auto u0 = [&domain_bounding_box](const Point<dim> &x) {
        const Point<dim> x_unit = domain_bounding_box.real_to_unit(x);
        double value = 1.0;
        for (unsigned int i = 0; i < dim; ++i) {
            value *= 4.0 * std::pow(x_unit[i] * (1.0 - x_unit[i]), 2);
        }
        return value;
    };

    // Time forcing component
    const auto g = [a, N](const double &t) { return std::exp(-a * std::cos(2.0 * N * M_PI * t)) / std::exp(a); };
    // Space forcing component
    const auto h = [&x0, sigma](const Point<dim> &x) { return std::exp(-(x - x0).norm_square() / std::pow(sigma, 2)); };
    // Complete forcing component
    const auto forcing_project = [&g, &h](const Point<dim> &x, const double &t) { return g(t) * h(x); };

    // f = du/dt - mu * laplacian(u) for the exact solution (5.1) of Picasso 1998:
    // u = beta(t) * exp(-50 * |x - c(t)|^2), with c_i(t) = 0.4 * t + 0.3 and beta(t) = 1 - exp(-50 * s(t)^2)
    const auto forcing_paper = [mu](const Point<dim> &x, const double &t) {
        const double s = t < 0.5 ? 0.98 * t + 0.01 : 1.0 - (0.98 * t + 0.01);
        const double ds_dt = t < 0.5 ? 0.98 : -0.98;
        const double beta = 1.0 - std::exp(-50.0 * s * s);
        const double dbeta_dt = 100.0 * s * ds_dt * std::exp(-50.0 * s * s);

        double r2 = 0.0;     // |x - c|^2
        double drift = 0.0;  // (x - c) . dc/dt
        for (unsigned int i = 0; i < dim; ++i) {
            const double d = x[i] - 0.4 * t - 0.3;
            r2 += d * d;
            drift += 0.4 * d;
        }
        return std::exp(-50.0 * r2) * (dbeta_dt + beta * (100.0 * drift - mu * (10000.0 * r2 - 100.0 * dim)));
    };

    std::function<double(const Point<dim> &, const double &)> f = forcing_project;
    if (forcing == "forcing_paper") {
        f = forcing_paper;
    }

    HeatQuad problem(mesh_file_name, output_directory_name, degree, T, theta, delta_t, mu, u0, f, alpha, tolerance,
                     omega_eta, omega_epsilon, omega_gamma);

    std::unique_ptr<Heat> problem;
    if (mesh_serial.all_reference_cells_are_simplex()) {
        std::cout << "Triangle mesh: global refinement and coarsening\n";
        problem = std::make_unique<HeatSimplex>(mesh_file_name, output_directory_name, degree, T, theta, delta_t, mu, f,
                                                u0, alpha, tolerance, omega_eta, omega_epsilon, omega_gamma);
    } else if (mesh_serial.all_reference_cells_are_hyper_cube()) {
        std::cout << "Quadrilateral mesh: local refinement and coarsening (p4est)\n";
        problem = std::make_unique<HeatQuad>(mesh_file_name, output_directory_name, degree, T, theta, delta_t, mu, f,
                                             u0, alpha, tolerance, omega_eta, omega_epsilon, omega_gamma);
    } else {
        return 1;
    }

    problem->run();

    return 0;
}