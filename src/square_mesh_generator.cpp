#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>

#include <iostream>
#include <string>

using namespace dealii;

int main(int argc, const char **argv) {
    if (argc != 3 && !(argc == 4 && std::string(argv[3]) == "--quads")) {
        std::cerr << "Usage: square_mesh_generator <size> "
                     "<num_subdivisions_per_side> [--quads]\n";
        std::exit(EXIT_FAILURE);
        return -1;
    }

    const double size = strtod(argv[1], NULL);
    const unsigned int num_subdivisions_per_side = static_cast<size_t>(atoi(argv[2]));

    if (size <= 0.0) {
        std::cerr << "Negative domain size not allowed.\n";
        std::exit(EXIT_FAILURE);
        return -1;
    }

    if (num_subdivisions_per_side == 0) {
        std::cerr << "Zero cells per side not allowed.\n";
        std::exit(EXIT_FAILURE);
        return -1;
    }

    Triangulation<2> triangulation;

    if (argc == 4) {
        GridGenerator::subdivided_hyper_rectangle(triangulation, {num_subdivisions_per_side, num_subdivisions_per_side},
                                                  Point<2>(0.0, 0.0), Point<2>(size, size));
    } else {
        // Each square is split into 2 triangles, so h = size / N
        GridGenerator::subdivided_hyper_rectangle_with_simplices(triangulation,
                                                                 {num_subdivisions_per_side, num_subdivisions_per_side},
                                                                 Point<2>(0.0, 0.0), Point<2>(size, size));
    }

    GridOut grid_out;
    grid_out.write_msh(triangulation, std::cout);

    return 0;
}