# nmpde-projects
### Organizing the source code
Please place all your sources into the `src` folder.

Binary files must not be uploaded to the repository (including executables).

Mesh files should not be uploaded to the repository. If applicable, upload `gmsh` scripts with suitable instructions to generate the meshes (and ideally a Makefile that runs those instructions). If not applicable, consider uploading the meshes to a different file sharing service, and providing a download link as part of the building and running instructions.

### Generating the mesh
With [Gmsh](https://gmsh.info) installed, run from the project root:
```bash
$ gmsh -2 mesh/square.geo -setnumber N 10 -setnumber L 1.0 -o mesh/square-10.msh
```
`N` is the number of subdivisions per side and `L` is the side length.

### Compiling
To build the executable, make sure you have loaded the needed modules with
```bash
$ module load gcc-glibc dealii
```
Then run the following commands:
```bash
$ mkdir build
$ cd build
$ cmake ..
$ make
```
The executable will be created into `build`, and can be executed through
```bash
$ ./executable-name
```