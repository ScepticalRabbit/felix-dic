//==============================================================================
// Gmsh 2D parametric plate-with-a-hole mesh (QUAD8) for dicstress
// Adapted from sim-bench (Lloyd Fletcher / CAVL)
//==============================================================================
SetFactory("OpenCASCADE");

General.Terminal = 0;
Geometry.PointLabels = 0;
Geometry.CurveLabels = 0;
Geometry.SurfaceLabels = 0;
Geometry.VolumeLabels = 0;

file_name = "out/mesh2d_holeplate.msh";

plate_width = 25.0;
plate_height = 35.0;
plate_diff = plate_height - plate_width;

hole_rad = plate_width / 8;
hole_loc_x = 0.0;
hole_loc_y = plate_height / 2;
hole_circ = 2 * Pi * hole_rad;

MR = 4;
hole_sect_nodes = 2 * Floor((5 * MR - 1) / 2) + 1;
plate_rad_nodes = 2 * Floor((5 * MR - 1) / 2) + 1;
plate_diff_nodes = 2 * Floor((4 * MR - 1) / 2);

plate_edge_nodes = Floor((hole_sect_nodes - 1) / 2) + 1;
elem_size = hole_circ / (4 * (hole_sect_nodes - 1));
tol = elem_size;
bias_factor = 1.1;

s1 = news;
Rectangle(s1) = {-plate_width/2, 0.0, 0.0, plate_width/2, plate_diff/2};
s2 = news;
Rectangle(s2) = {0.0, 0.0, 0.0, plate_width/2, plate_diff/2};
s3 = news;
Rectangle(s3) = {-plate_width/2, plate_diff/2, 0.0,
                 plate_width/2, plate_width/2};
s4 = news;
Rectangle(s4) = {0.0, plate_diff/2, 0.0, plate_width/2, plate_width/2};
s5 = news;
Rectangle(s5) = {-plate_width/2, plate_width/2 + plate_diff/2, 0.0,
                 plate_width/2, plate_width/2};
s6 = news;
Rectangle(s6) = {0.0, plate_width/2 + plate_diff/2, 0.0,
                 plate_width/2, plate_width/2};
s7 = news;
Rectangle(s7) = {-plate_width/2, plate_height - plate_diff/2, 0.0,
                 plate_width/2, plate_diff/2};
s8 = news;
Rectangle(s8) = {0.0, plate_height - plate_diff/2, 0.0,
                 plate_width/2, plate_diff/2};

BooleanFragments{ Surface{s1}; Delete; }
                { Surface{s2,s3,s4,s5,s6,s7,s8}; Delete; }

c2 = newc; Circle(c2) = {hole_loc_x, hole_loc_y, 0.0, hole_rad};
cl2 = newcl; Curve Loop(cl2) = {c2};
s9 = news; Plane Surface(s9) = {cl2};
BooleanDifference{ Surface{s3,s4,s5,s6}; Delete; }{ Surface{s9}; Delete; }

Transfinite Curve{31,24} = plate_rad_nodes Using Progression bias_factor;
Transfinite Curve{26,28} = plate_rad_nodes Using Progression 1/bias_factor;
Transfinite Curve{1,5,3,7,23,29,30,34,14,17,19,22} = plate_edge_nodes;
Transfinite Curve{32,33,25,27} = hole_sect_nodes;
Transfinite Curve{4,2,6,20,18,21} = plate_diff_nodes;

Transfinite Surface{s1} = {1,2,3,4};
Recombine Surface{s1};
Transfinite Surface{s2} = {2,5,6,3};
Recombine Surface{s2};
Transfinite Surface{s3} = {17,18,3,16};
Recombine Surface{s3};
Transfinite Surface{s4} = {18,19,20,3};
Recombine Surface{s4};
Transfinite Surface{s5} = {17,21,10,16};
Recombine Surface{s5};
Transfinite Surface{s6} = {19,21,10,20};
Recombine Surface{s6};
Transfinite Surface{s7} = {11,10,13,14};
Recombine Surface{s7};
Transfinite Surface{s8} = {10,12,15,13};
Recombine Surface{s8};

Physical Surface("plate") = {Surface{:}};

pc1() = Curve In BoundingBox{
    -plate_width/2-tol, 0.0-tol, 0.0-tol,
    plate_width/2+tol, 0.0+tol, 0.0+tol};
Physical Curve("bc-bot") = {pc1(0), pc1(1)};

pc2() = Curve In BoundingBox{
    -plate_width/2-tol, plate_height-tol, 0.0-tol,
    plate_width/2+tol, plate_height+tol, 0.0+tol};
Physical Curve("bc-top") = {pc2(0), pc2(1)};

p_bot() = Point In BoundingBox{-tol, -tol, -tol, tol, tol, tol};
Physical Point("bc-bot-mid") = {p_bot(0)};

p_top() = Point In BoundingBox{
    -tol, plate_height-tol, -tol, tol, plate_height+tol, tol};
Physical Point("bc-top-mid") = {p_top(0)};

Mesh.ElementOrder = 2;
Mesh.SecondOrderIncomplete = 1;

Mesh 2;
Save Str(file_name);
