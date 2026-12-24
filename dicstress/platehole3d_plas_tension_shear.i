#-------------------------------------------------------------------------
# dicstress: 3D Plate-with-a-Hole Large-Deformation Plasticity
# Case 2: Combined Tension + In-Plane Shear + Out-of-Plane Bending (disp_z)
#-------------------------------------------------------------------------

EMod = 200e3
PRatio = 0.3
Yield = 200
HardMod = 1000

endTime = 1.0
timeStep = 0.1
maxDispY = 2.0
maxDispX = 3.0
maxTwistZ = 1.1
topDispRateY = ${fparse maxDispY / endTime}
topDispRateX = ${fparse maxDispX / endTime}

[GlobalParams]
    displacements = 'disp_x disp_y disp_z'
[]

[Mesh]
    type = FileMesh
    file = 'out/mesh3d_holeplate.msh'
[]

[Physics/SolidMechanics/QuasiStatic]
    [all]
        strain = FINITE
        incremental = true
        add_variables = true
        use_automatic_differentiation = true
        material_output_family = MONOMIAL
        material_output_order = CONSTANT
    []
[]

[Materials]
    [elasticity]
        type = ADComputeIsotropicElasticityTensor
        youngs_modulus = ${EMod}
        poissons_ratio = ${PRatio}
    []

    [radial_return_stress]
        type = ADComputeMultipleInelasticStress
        inelastic_models = 'isoplas'
    []

    [isoplas]
        type = ADIsotropicPlasticityStressUpdate
        yield_stress = ${Yield}
        hardening_constant = ${HardMod}
        relative_tolerance = 1e-9
        absolute_tolerance = 1e-9
    []
[]

[BCs]
    [bottom_x]
        type = ADDirichletBC
        variable = disp_x
        boundary = 'bc-bot'
        value = 0.0
    []
    [bottom_y]
        type = ADDirichletBC
        variable = disp_y
        boundary = 'bc-bot'
        value = 0.0
    []
    [bottom_z]
        type = ADDirichletBC
        variable = disp_z
        boundary = 'bc-bot'
        value = 0.0
    []
    [top_y]
        type = ADFunctionDirichletBC
        variable = disp_y
        boundary = 'bc-top'
        function = '${topDispRateY}*t'
    []
    [top_x]
        type = ADFunctionDirichletBC
        variable = disp_x
        boundary = 'bc-top'
        function = '${topDispRateX}*t'
    []
    [top_z_twist]
        type = ADFunctionDirichletBC
        variable = disp_z
        boundary = 'bc-top'
        function = '-(x / 12.5) * ${maxTwistZ} * t'
    []
[]

[Preconditioning]
    [SMP]
        type = SMP
        full = true
    []
[]

[Executioner]
    type = Transient
    solve_type = NEWTON
    automatic_scaling = true
    petsc_options = '-snes_converged_reason'
    petsc_options_iname = '-pc_type -ksp_type -ksp_gmres_restart'
    petsc_options_value = 'lu gmres 30'

    l_max_its = 100
    l_tol = 1e-6
    nl_max_its = 50
    nl_rel_tol = 1e-6
    nl_abs_tol = 1e-6

    end_time = ${endTime}
    dt = ${timeStep}
    dtmin = 1e-5
    dtmax = 0.25

    [TimeStepper]
        type = IterationAdaptiveDT
        dt = ${timeStep}
        optimal_iterations = 8
        iteration_window = 2
        growth_factor = 1.2
        cutback_factor = 0.5
    []

    [Predictor]
        type = SimplePredictor
        scale = 1
    []
[]

[Outputs]
    file_base = 'out/platehole3d_plas_tension_shear'
    exodus = true
    csv = false
[]
