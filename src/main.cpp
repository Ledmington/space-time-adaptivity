#include "Heat.hpp"

#include <string_view>

void
print_usage(std::ostream &out, const char *program_name)
{
  out << "Usage: " << program_name << " -i <mesh_file.msh>\n"
      << "\n"
      << "Options:\n"
      << "  -i, --input <file>  Mesh file to read (required)\n"
      << "  -h, --help          Show this help message and exit\n";
}

int
main(int argc, char *argv[])
{
  constexpr unsigned int dim = Heat::dim;

  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv);

  // Only rank 0 prints messages, to avoid one copy per process.
  const bool is_root = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;

  std::string mesh_file_name;

  for (int i = 1; i < argc; ++i)
    {
      const std::string_view arg = argv[i];

      if (arg == "-h" || arg == "--help")
        {
          if (is_root)
            print_usage(std::cout, argv[0]);
          return 0;
        }
      else if (arg == "-i" || arg == "--input")
        {
          if (i + 1 >= argc)
            {
              if (is_root)
                {
                  std::cerr << "Error: option " << arg
                            << " requires an argument.\n\n";
                  print_usage(std::cerr, argv[0]);
                }
              return 1;
            }
          mesh_file_name = argv[++i];
        }
      else
        {
          if (is_root)
            {
              std::cerr << "Error: unknown option '" << arg << "'.\n\n";
              print_usage(std::cerr, argv[0]);
            }
          return 1;
        }
    }

  if (mesh_file_name.empty())
    {
      if (is_root)
        {
          std::cerr << "Error: no mesh file name provided.\n\n";
          print_usage(std::cerr, argv[0]);
        }
      return 1;
    }

  const auto mu = [](const Point<dim> & /*p*/) { return 0.1; };
  const auto f  = [](const Point<dim>  &/*p*/, const double  &/*t*/) {
    return 0.0;
  };

  Heat problem(/*mesh_filename = */ mesh_file_name,
               /* degree = */ 1,
               /* T = */ 1.0,
               /* theta = */ 0.0,
               /* delta_t = */ 0.0025,
               mu,
               f);

  problem.run();

  return 0;
}