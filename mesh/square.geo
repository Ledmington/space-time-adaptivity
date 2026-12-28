// Square [0, L]^2 split into N x N quadrilaterals.

DefineConstant[ N = 10 ];   // subdivisions per side
DefineConstant[ L = 1.0 ];  // side length

Point(1) = {0, 0, 0};
Point(2) = {L, 0, 0};
Point(3) = {L, L, 0};
Point(4) = {0, L, 0};

Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};

Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

Transfinite Curve {1, 2, 3, 4} = N + 1;
Transfinite Surface {1};
Recombine Surface {1};

Physical Curve(1) = {4};  Physical Curve(2) = {2};   // left, right
Physical Curve(3) = {1};  Physical Curve(4) = {3};   // bottom, top
Physical Surface(10) = {1};

Mesh.MshFileVersion = 2.2;
