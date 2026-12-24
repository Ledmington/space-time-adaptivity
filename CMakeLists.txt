cmake_minimum_required(VERSION 3.12.0)
project(space_time_adaptivity LANGUAGES CXX)

include(cmake-common.cmake)

add_executable(square_mesh_generator src/square_mesh_generator.cpp)
deal_ii_setup_target(square_mesh_generator)

add_executable(main src/main.cpp src/Heat.cpp src/HeatSimplex.cpp src/HeatQuad.cpp)
deal_ii_setup_target(main)
