from petsc4py import PETSc
import numpy as np
from ufl import (
    TestFunction,
    TrialFunction,
    div,
    dot,
    grad,
    nabla_grad,
    inner,
    outer,
    split,
    Identity,
    derivative,
    sqrt,
    exp,
    min_value,
    max_value,
    FacetNormal,
    Measure,
    SpatialCoordinate,
    CellDiameter,
    as_vector,
    adjoint,
    conditional,
)
from basix.ufl import element, mixed_element
from dolfinx import la, default_scalar_type, log
from dolfinx.fem import (
    Constant,
    Expression,
    Function,
    dirichletbc,
    DirichletBC,
    functionspace,
    locate_dofs_topological,
    form,
    assemble_scalar,
)

from dolfinx.fem.petsc import LinearProblem, NonlinearProblem

from dolfinx.nls.petsc import NewtonSolver
from dolfinx.io import XDMFFile, VTXWriter
from mpi4py import MPI
from pathlib import Path


################# Wall Distance PDE
def get_dist_BCs(mesh, D, ID_Wall_other, ID_Wall_bot, fdim, fd):
    ################# Define Distance Boundary Conditions
    wall_dofs_other_d = locate_dofs_topological(D, fdim, fd.find(ID_Wall_other))
    bc_wall_other_d = dirichletbc(PETSc.ScalarType(0.0), wall_dofs_other_d, D)
    wall_dofs_bot_d = locate_dofs_topological(D, fdim, fd.find(ID_Wall_bot))
    bc_wall_bot_d = dirichletbc(PETSc.ScalarType(0.0), wall_dofs_bot_d, D)
    BCs_d = [bc_wall_other_d, bc_wall_bot_d]

    return BCs_d


def solve_dist(mesh, d, d_test, dx, BCs_d):

    ################# Define distance FEM Problem
    a = inner(grad(d), grad(d_test)) * dx
    L = d_test * dx

    ################# Solve distance FEM Problem
    problem_poiss = LinearProblem(
        a,
        L,
        bcs=BCs_d,
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
        petsc_options_prefix="Poisson_distance",
    )

    phi_ = problem_poiss.solve()
    grad_phi_sq_ = inner(grad(phi_), grad(phi_))
    d_ = max_value(sqrt(grad_phi_sq_ + 2 * phi_) - sqrt(grad_phi_sq_), 1e-12)

    return d_


################# Primal PDE
def get_primal_BCs(mesh, W, V_sub, nu_ref, ID_In, ID_Wall_other, ID_Wall_bot, fdim, fd):
    nu_t_in = Constant(mesh, default_scalar_type(3 * nu_ref))  # Wrap as a constant

    # Locate DOFs
    in_dofs_v = locate_dofs_topological((W.sub(0), V_sub), fdim, fd.find(ID_In))
    in_dofs_nu = locate_dofs_topological((W.sub(2)), fdim, fd.find(ID_In))

    wall_dofs_other_v = locate_dofs_topological(
        (W.sub(0), V_sub), fdim, fd.find(ID_Wall_other)
    )
    wall_dofs_other_nu = locate_dofs_topological(
        (W.sub(2)), fdim, fd.find(ID_Wall_other)
    )
    wall_dofs_bot_v = locate_dofs_topological(
        (W.sub(0), V_sub), fdim, fd.find(ID_Wall_bot)
    )
    wall_dofs_bot_nu = locate_dofs_topological((W.sub(2)), fdim, fd.find(ID_Wall_bot))

    # Create BCs
    u_in = Function(V_sub)
    u_in.interpolate(inflow)
    bc_inlet = dirichletbc(u_in, in_dofs_v, W.sub(0))
    bc_inlet_nu = dirichletbc(nu_t_in, in_dofs_nu, W.sub(2))

    u_wall = Function(V_sub)
    u_wall.interpolate(noslip)
    bc_wall_other = dirichletbc(u_wall, wall_dofs_other_v, W.sub(0))
    bc_wall_other_nu = dirichletbc(
        PETSc.ScalarType(nu_t_wall), wall_dofs_other_nu, W.sub(2)
    )
    bc_wall_bot = dirichletbc(u_wall, wall_dofs_bot_v, W.sub(0))
    bc_wall_bot_nu = dirichletbc(
        PETSc.ScalarType(nu_t_wall), wall_dofs_bot_nu, W.sub(2)
    )

    # Collect BCs
    BCs_main = [
        bc_inlet,
        bc_wall_other,
        bc_wall_bot,
        bc_inlet_nu,
        bc_wall_other_nu,
        bc_wall_bot_nu,
    ]

    return BCs_main


def form_residual(mesh, up, vq, d_, u_1, nt_1, dx):

    # Split trial and test function
    u, p, nt = split(up)
    v, q, z = split(vq)

    ################ SA Variables

    # SA parameter constants
    cb1 = 0.1355
    sigma = 2.0 / 3.0
    cb2 = 0.622
    kappa = 0.41
    cw2 = 0.3
    cw3 = 2.0
    cv1 = 7.1
    ct3 = 1.2
    ct4 = 0.5
    cw1 = (cb1 / (kappa * kappa)) + (1 + cb2) / sigma

    # Turbulent eddy viscosity
    X = nt / nu
    fv1 = (X * X * X) / (X * X * X + cv1 * cv1 * cv1)
    nu_turb = nt * fv1

    # Vorticity magnitude
    Wij = 0.5 * (grad(u) - grad(u).T)
    Omega = abs(u[1].dx(0) - u[0].dx(1))

    # Other relevant terms
    ft2 = ct3 * exp(-ct4 * X * X)
    fv2 = 1 - (X / (1 + X * fv1))
    S_tilda = max_value(Omega + (nt / (kappa * kappa * d_ * d_)) * fv2, 0.3 * Omega)
    S_safe = max_value(S_tilda, 1e-12)  # Prevent div by 0
    r = min_value((nt / (S_safe * kappa * kappa * d_ * d_)), 10)
    g = r + cw2 * ((r**6) - r)
    fw = g * ((1 + cw3**6) / (g**6 + cw3**6)) ** (1 / 6)

    ################ SA Term

    L_SA_0 = ((nt - nt_1) / dt) * z * dx
    L_SA_1 = dot(u, grad(nt)) * z * dx  # Advection
    L_SA_2 = -cb1 * (1 - ft2) * S_tilda * nt * z * dx  # Production
    L_SA_3 = (
        (cw1 * fw - (cb1 / (kappa * kappa)) * ft2) * (nt / d_) * (nt / d_) * z * dx
    )  # Destruction
    L_SA_4 = (1 / sigma) * inner((nu + nt) * grad(nt), grad(z)) * dx
    L_SA_5 = -(1 / sigma) * (cb2 * inner(grad(nt), grad(nt))) * z * dx

    L_SA = L_SA_1 + L_SA_2 + L_SA_3 + L_SA_4 + L_SA_5
    L_SA_unst = L_SA + L_SA_0

    ################ Weak/Variational Form of IC NS

    L_0 = inner(u - u_1, v) / dt * dx
    L_1 = div(u) * q * dx  # Continuity eqn (scaled for symmetry)

    L_2 = (
        dot(dot(u, nabla_grad(u)), v) * dx
        + 1.0 / 2.0 * dot(div(u) * u, v) * dx
        - (1.0 / rho) * p * div(v) * dx
    )  # 2 Convective Skew-Symmetric terms and Pressure Term

    L_3 = (
        (nu + nu_turb)
        * inner(
            nabla_grad(u) + nabla_grad(u).T - 2.0 / 3.0 * div(u) * iden, nabla_grad(v)
        )
        * dx
    )  # Diffusive Term

    ################ SUPG Stabilization

    # Stabilization parameters
    h = CellDiameter(mesh)
    mag_u = sqrt(inner(u, u) + 1e-12)
    tau_mom_unst = (
        (2 / dt) * (2 / dt)
        + (2 * mag_u / h) * (2 * mag_u / h)
        + (4 * (nu + nu_turb) / (h * h)) * (4 * (nu + nu_turb) / (h * h))
    ) ** (-1 / 2)
    tau_mom_st = (
        (2 * mag_u / h) * (2 * mag_u / h)
        + (4 * (nu + nu_turb) / (h * h)) * (4 * (nu + nu_turb) / (h * h))
    ) ** (-1 / 2)

    tau_c_st = 0.5 * h * mag_u
    tau_c_unst = 0.5 * h * mag_u

    tau_sa_unst = (
        (2 / dt) * (2 / dt)
        + (2 * mag_u / h) * (2 * mag_u / h)
        + (4 * ((nu + nt) / sigma) / (h * h)) * (4 * ((nu + nt) / sigma) / (h * h))
    ) ** (-1 / 2)
    tau_sa_st = (
        (2 * mag_u / h) * (2 * mag_u / h)
        + (4 * ((nu + nt) / sigma) / (h * h)) * (4 * ((nu + nt) / sigma) / (h * h))
    ) ** (-1 / 2)

    # Momentum equation strong form residual and stabilization
    R_mom_strong_st = div(
        outer(u, u)
        + (1.0 / rho) * p * iden
        - (nu + nu_turb) * (grad(u) + grad(u).T - (2.0 / 3.0) * div(u) * iden)
    )

    R_mom_strong_unst = ((u - u_1) / dt) + R_mom_strong_st

    L_mom_supg_st = inner(R_mom_strong_st, dot(tau_mom_st * grad(v), u)) * dx
    L_mom_supg_unst = inner(R_mom_strong_unst, dot(tau_mom_unst * grad(v), u)) * dx

    L_mom_grad_div_st = tau_c_st * div(u) * div(v) * dx
    L_mom_grad_div_unst = tau_c_unst * div(u) * div(v) * dx

    L_mom_stab_st = L_mom_supg_st + L_mom_grad_div_st
    L_mom_stab_unst = L_mom_supg_unst + L_mom_grad_div_unst

    # nu_tilda equation strong form residual and stabilization
    R_nt_strong_st = (
        dot(u, grad(nt))
        - cb1 * (1 - ft2) * S_tilda * nt
        + (cw1 * fw - (cb1 / (kappa * kappa)) * ft2) * (nt / d_) * (nt / d_)
        - (1 / sigma)
        * (div((nu + nt) * (grad(nt))) + (cb2 * inner(grad(nt), grad(nt))))
    )

    R_nt_strong_unst = R_nt_strong_st + ((nt - nt_1) / dt)

    L_nt_stab_st = inner(R_nt_strong_st, dot(tau_sa_st * grad(z), u)) * dx
    L_nt_stab_unst = inner(R_nt_strong_unst, dot(tau_sa_unst * grad(z), u)) * dx

    L = L_1 + L_2 + L_3 + L_mom_stab_st + L_SA + L_nt_stab_st  # Steady-state sim
    L_unst = L_1 + L_2 + L_3 + L_0 + L_mom_stab_unst + L_SA_unst + L_nt_stab_unst

    return L, L_unst


################ Get Adjoint problem BCs
def get_adjoint_BCs(mesh, W, V_sub, ID_In, ID_Wall_other, ID_Wall_bot, fdim, fd):

    # Locate DOFs
    in_dofs_v = locate_dofs_topological((W.sub(0), V_sub), fdim, fd.find(ID_In))
    in_dofs_nu = locate_dofs_topological((W.sub(2)), fdim, fd.find(ID_In))

    wall_dofs_other_v = locate_dofs_topological(
        (W.sub(0), V_sub), fdim, fd.find(ID_Wall_other)
    )
    wall_dofs_other_nu = locate_dofs_topological(
        (W.sub(2)), fdim, fd.find(ID_Wall_other)
    )
    wall_dofs_bot_v = locate_dofs_topological(
        (W.sub(0), V_sub), fdim, fd.find(ID_Wall_bot)
    )
    wall_dofs_bot_nu = locate_dofs_topological((W.sub(2)), fdim, fd.find(ID_Wall_bot))

    # Create BCs
    u_in_adj = Function(V_sub)
    u_in_adj.interpolate(noslip)
    bc_inlet_adj = dirichletbc(u_in_adj, in_dofs_v, W.sub(0))
    bc_inlet_nu_adj = dirichletbc(PETSc.ScalarType(0.0), in_dofs_nu, W.sub(2))

    u_wall = Function(V_sub)
    u_wall.interpolate(noslip)
    bc_wall_other_adj = dirichletbc(u_wall, wall_dofs_other_v, W.sub(0))
    bc_wall_other_nu_adj = dirichletbc(
        PETSc.ScalarType(nu_t_wall), wall_dofs_other_nu, W.sub(2)
    )
    bc_wall_bot_adj = dirichletbc(u_wall, wall_dofs_bot_v, W.sub(0))
    bc_wall_bot_nu_adj = dirichletbc(
        PETSc.ScalarType(nu_t_wall), wall_dofs_bot_nu, W.sub(2)
    )

    # Collect BCs
    BCs_adj = [
        bc_inlet_adj,
        bc_wall_other_adj,
        bc_wall_bot_adj,
        bc_inlet_nu_adj,
        bc_wall_other_nu_adj,
        bc_wall_bot_nu_adj,
    ]

    return BCs_adj


################ Form Adjoint problem
def form_adjoint_prob(L, up, du, vq, J):
    # Define adjoint and derivatives
    dRdu_sym = derivative(L, up, du)  # Residual Jacobian
    dRdu_T_sym = adjoint(dRdu_sym)  # Swaps trial and test funcs
    dJdu_sym = derivative(J, up, vq)

    # Form the adjoint problem
    print("Solving adjoint problem")
    problem_adj = LinearProblem(
        dRdu_T_sym,
        -dJdu_sym,
        bcs=BCs_adj,
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
        petsc_options_prefix="Adjoint",
    )

    return problem_adj


################# MPI
comm = MPI.COMM_WORLD
rank = MPI.COMM_WORLD.Get_rank()


################# Set Key Solver Parameters
tol = 1e-7  # Tolerance
K = 1  # Polynomial Degree


################# Set Key Solver Parameters
Re = 5100  # Reynolds Number
c_ref = 1.0  # Reference length scale
rho_ref = 1.0  # Reference Density
vel_ref = 1.0  # Reference Velocity
nu_ref = vel_ref * c_ref / Re  # Reference kinematic viscosity
vel_i = vel_ref  # Initial Velocity (set equal to velocity over the domain)
vel_in = vel_ref  # Inlet Velocity
# p_out = 0.0  # Outlet Pressure (arbitrary choice)
nu_t_wall = 0.0  # Wall eddy viscosity
nu_t_ff = 3 * nu_ref  # Wall eddy viscosity in the farfield

################# Pseudo Time-Stepping Parameters
dt0 = 1e-3  # Initial time step
dt_min = 1e-7  # Minimum dt to tolerate before killing the sim
dt_max = 1e20  # Max time step
dt_min_exit = 1e4  # Minimum dt to hit before you can exit time loop
dt_increase_fac = 2.0  # How much to increase time step if going well
dt_decrease_fac = 5.0  # How much to decrease time step if failed to converge
max_ts = 150  # Maximum number of time steps
tol_exit = 1e-3  # Exit pseudo-time stepping if relative decrease is less than this

################# Newton method parameters
max_newt = 20  # Maximum number of Newton iterations per time step
ls_order = 3  # Line search order
mu_1 = 1e-4  # Backtracking line search fac


################# Read in Mesh
with XDMFFile(MPI.COMM_WORLD, "make_bstep_mesh/moin_backwards_step.xdmf", "r") as xdmf:
    mesh = xdmf.read_mesh(name="Grid")
    cd = xdmf.read_meshtags(mesh, name="Grid")
mesh.topology.create_connectivity(mesh.topology.dim, mesh.topology.dim - 1)

with XDMFFile(
    MPI.COMM_WORLD, "make_bstep_mesh/moin_backwards_step_facets.xdmf", "r"
) as xdmf:
    fd = xdmf.read_meshtags(mesh, name="Grid")
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

tdim = mesh.topology.dim
fdim = tdim - 1


ds = Measure("ds", domain=mesh, subdomain_data=fd, metadata={"quadrature_degree": 6})
dx = Measure("dx", domain=mesh, metadata={"quadrature_degree": 6})

x = SpatialCoordinate(mesh)

# Boundary Tags
ID_In = 8
ID_Out = 9
ID_Wall_other = 10
ID_Wall_bot = 11


################# Define Finite Element Space for Distance computation
D_el = element("Lagrange", mesh.basix_cell(), K)  # Distance Element

################# Define Distance Function Spaces
D = functionspace(mesh, D_el)

################# Define Distance Trial and Test Functions
d = TrialFunction(D)
d_test = TestFunction(D)

################# Get wall distance field
BCs_d = get_dist_BCs(mesh, D, ID_Wall_other, ID_Wall_bot, fdim, fd)
d_ = solve_dist(mesh, d, d_test, dx, BCs_d)


################# Define Distance Boundary Conditions
# wall_dofs_other_d = locate_dofs_topological(D, fdim, fd.find(ID_Wall_other))
# bc_wall_other_d = dirichletbc(PETSc.ScalarType(0.0), wall_dofs_other_d, D)
# wall_dofs_bot_d = locate_dofs_topological(D, fdim, fd.find(ID_Wall_bot))
# bc_wall_bot_d = dirichletbc(PETSc.ScalarType(0.0), wall_dofs_bot_d, D)
# BCs_d = [bc_wall_other_d, bc_wall_bot_d]
#
################## Define distance FEM Problem
# a = inner(grad(d), grad(d_test)) * dx
# L = d_test * dx
#
#
################## Solve distance FEM Problem
# problem_poiss = LinearProblem(
#    a,
#    L,
#    bcs=BCs_d,
#    petsc_options={
#        "ksp_type": "preonly",
#        "pc_type": "lu",
#        "pc_factor_mat_solver_type": "mumps",
#    },
#    petsc_options_prefix="Poisson_distance",
# )
#
# phi_ = problem_poiss.solve()
# grad_phi_sq_ = inner(grad(phi_), grad(phi_))
## d_ = sqrt(grad_phi_sq_ + 2 * phi_) - sqrt(grad_phi_sq_)
# d_ = max_value(sqrt(grad_phi_sq_ + 2 * phi_) - sqrt(grad_phi_sq_), 1e-12)

################# Define Primary Finite Element Spaces
U_el = element(
    "Lagrange", mesh.basix_cell(), K + 1, shape=(mesh.geometry.dim,)
)  # Velocity Element
P_el = element("Lagrange", mesh.basix_cell(), K)  # Pressure Element
Nu_tilda_el = element("Lagrange", mesh.basix_cell(), K)  # Working Viscosity Element


################# Define Mixed Function Spaces
W_el = mixed_element([U_el, P_el, Nu_tilda_el])  # Define Mixed element
W = functionspace(mesh, W_el)  # Define Mixed Function Space


################# Define Trial and Test Functions
du = TrialFunction(W)  # For Jacobian
up = Function(W)
u, p, nt = split(up)

vq = TestFunction(W)
v, q, z = split(vq)


################# Define Function Spaces
V_sub, V_map = W.sub(0).collapse()
D_sub, D_map = W.sub(2).collapse()

u_1 = Function(V_sub)
nt_1 = Function(D_sub)


################# Define Initial conditions
u_1.interpolate(lambda x: np.stack((np.full(x.shape[1], vel_in), np.zeros(x.shape[1]))))
nt_1.interpolate(lambda x: np.full(x.shape[1], 3 * nu_ref))

up.sub(0).interpolate(u_1)
up.sub(2).interpolate(nt_1)
up.x.scatter_forward()


################ Define Primitive Boundary Conditions


# Uniform inflow
# def inflow(x):
#    return np.stack((np.full(x.shape[1], vel_in), np.zeros(x.shape[1])))


# Parabolic inflow
# def inflow(x):
#    eta = (x[1] - 0) / (1)
#    ux = 6.0 * vel_in * eta * (1.0 - eta)
#    return np.stack((ux, np.zeros_like(ux)))


# Turbulent inflow approximation fully developed
def inflow(x):
    umax = (8.0 / 7.0) * vel_in
    vel_in_turb = umax * (1.0 - (np.abs(x[1] - 2.5) / 2.5)) ** (1 / 7)
    return np.stack((np.full(x.shape[1], vel_in_turb), np.zeros(x.shape[1])))


def noslip(x):
    return np.stack((np.zeros(x.shape[1]), np.zeros(x.shape[1])))


# Get BCs
BCs_main = get_primal_BCs(
    mesh, W, V_sub, nu_ref, ID_In, ID_Wall_other, ID_Wall_bot, fdim, fd
)


# nu_t_in = Constant(mesh, default_scalar_type(3 * nu_ref))  # Wrap as a constant
#
## Locate DOFs
# in_dofs_v = locate_dofs_topological((W.sub(0), V_sub), fdim, fd.find(ID_In))
# in_dofs_nu = locate_dofs_topological((W.sub(2)), fdim, fd.find(ID_In))
#
# out_dofs_p = locate_dofs_topological((W.sub(1)), fdim, fd.find(ID_Out))
# out_dofs_nu = locate_dofs_topological((W.sub(2)), fdim, fd.find(ID_Out))
#
# wall_dofs_other_v = locate_dofs_topological(
#    (W.sub(0), V_sub), fdim, fd.find(ID_Wall_other)
# )
# wall_dofs_other_nu = locate_dofs_topological((W.sub(2)), fdim, fd.find(ID_Wall_other))
# wall_dofs_bot_v = locate_dofs_topological((W.sub(0), V_sub), fdim, fd.find(ID_Wall_bot))
# wall_dofs_bot_nu = locate_dofs_topological((W.sub(2)), fdim, fd.find(ID_Wall_bot))
#
## Create BCs
# u_in = Function(V_sub)
# u_in.interpolate(inflow)
# bc_inlet = dirichletbc(u_in, in_dofs_v, W.sub(0))
# bc_inlet_nu = dirichletbc(nu_t_in, in_dofs_nu, W.sub(2))
#
#
# u_wall = Function(V_sub)
# u_wall.interpolate(noslip)
# bc_wall_other = dirichletbc(u_wall, wall_dofs_other_v, W.sub(0))
# bc_wall_other_nu = dirichletbc(
#    PETSc.ScalarType(nu_t_wall), wall_dofs_other_nu, W.sub(2)
# )
# bc_wall_bot = dirichletbc(u_wall, wall_dofs_bot_v, W.sub(0))
# bc_wall_bot_nu = dirichletbc(PETSc.ScalarType(nu_t_wall), wall_dofs_bot_nu, W.sub(2))
#
#
## Collect BCs
# BCs_main = [
#    bc_inlet,
#    bc_wall_other,
#    bc_wall_bot,
#    bc_inlet_nu,
#    bc_wall_other_nu,
#    bc_wall_bot_nu,
# ]


################ Weak Formulation Constants
iden = Identity(2)  # Identity Matrix
nu = Constant(mesh, default_scalar_type(nu_ref))
rho = Constant(mesh, default_scalar_type(rho_ref))
dt = Constant(mesh, default_scalar_type(dt0))
n = FacetNormal(mesh)


################ SA Variables


# SA parameter constants
# cb1 = 0.1355
# sigma = 2.0 / 3.0
# cb2 = 0.622
# kappa = 0.41
# cw2 = 0.3
# cw3 = 2.0
# cv1 = 7.1
# ct3 = 1.2
# ct4 = 0.5
# cw1 = (cb1 / (kappa * kappa)) + (1 + cb2) / sigma
#
## Turbulent eddy viscosity
# X = nt / nu
# fv1 = (X * X * X) / (X * X * X + cv1 * cv1 * cv1)
# nu_turb = nt * fv1
#
## Vorticity magnitude
# Wij = 0.5 * (grad(u) - grad(u).T)
# Omega = abs(u[1].dx(0) - u[0].dx(1))
#
## Other relevant terms
# ft2 = ct3 * exp(-ct4 * X * X)
# fv2 = 1 - (X / (1 + X * fv1))
# S_tilda = max_value(Omega + (nt / (kappa * kappa * d_ * d_)) * fv2, 0.3 * Omega)
# S_safe = max_value(S_tilda, 1e-12)  # Prevent div by 0
# r = min_value((nt / (S_safe * kappa * kappa * d_ * d_)), 10)
# g = r + cw2 * ((r**6) - r)
# fw = g * ((1 + cw3**6) / (g**6 + cw3**6)) ** (1 / 6)
#
#
################# SA Term
#
# L_SA_0 = ((nt - nt_1) / dt) * z * dx
# L_SA_1 = dot(u, grad(nt)) * z * dx  # Advection
# L_SA_2 = -cb1 * (1 - ft2) * S_tilda * nt * z * dx  # Production
# L_SA_3 = (
#    (cw1 * fw - (cb1 / (kappa * kappa)) * ft2) * (nt / d_) * (nt / d_) * z * dx
# )  # Destruction
# L_SA_4 = (1 / sigma) * inner((nu + nt) * grad(nt), grad(z)) * dx
# L_SA_5 = -(1 / sigma) * (cb2 * inner(grad(nt), grad(nt))) * z * dx
#
# L_SA = L_SA_1 + L_SA_2 + L_SA_3 + L_SA_4 + L_SA_5
# L_SA_unst = L_SA + L_SA_0
#
#
################# Weak/Variational Form of IC NS
#
# L_0 = inner(u - u_1, v) / dt * dx
# L_1 = div(u) * q * dx  # Continuity eqn (scaled for symmetry)
#
# L_2 = (
#    dot(dot(u, nabla_grad(u)), v) * dx
#    + 1.0 / 2.0 * dot(div(u) * u, v) * dx
#    - (1.0 / rho) * p * div(v) * dx
# )  # 2 Convective Skew-Symmetric terms and Pressure Term
#
# L_3 = (
#    (nu + nu_turb)
#    * inner(nabla_grad(u) + nabla_grad(u).T - 2.0 / 3.0 * div(u) * iden, nabla_grad(v))
#    * dx
# )  # Diffusive Term
#
#
################# SUPG Stabilization
#
## Stabilization parameters
# h = CellDiameter(mesh)
# mag_u = sqrt(inner(u, u) + 1e-12)
# tau_mom_unst = (
#    (2 / dt) * (2 / dt)
#    + (2 * mag_u / h) * (2 * mag_u / h)
#    + (4 * (nu + nu_turb) / (h * h)) * (4 * (nu + nu_turb) / (h * h))
# ) ** (-1 / 2)
# tau_mom_st = (
#    (2 * mag_u / h) * (2 * mag_u / h)
#    + (4 * (nu + nu_turb) / (h * h)) * (4 * (nu + nu_turb) / (h * h))
# ) ** (-1 / 2)
#
# tau_c_st = 0.5 * h * mag_u
# tau_c_unst = 0.5 * h * mag_u
#
# tau_sa_unst = (
#    (2 / dt) * (2 / dt)
#    + (2 * mag_u / h) * (2 * mag_u / h)
#    + (4 * ((nu + nt) / sigma) / (h * h)) * (4 * ((nu + nt) / sigma) / (h * h))
# ) ** (-1 / 2)
# tau_sa_st = (
#    (2 * mag_u / h) * (2 * mag_u / h)
#    + (4 * ((nu + nt) / sigma) / (h * h)) * (4 * ((nu + nt) / sigma) / (h * h))
# ) ** (-1 / 2)
#
## Momentum equation strong form residual and stabilization
# R_mom_strong_st = div(
#    outer(u, u)
#    + (1.0 / rho) * p * iden
#    - (nu + nu_turb) * (grad(u) + grad(u).T - (2.0 / 3.0) * div(u) * iden)
# )
#
# R_mom_strong_unst = ((u - u_1) / dt) + R_mom_strong_st
#
# L_mom_supg_st = inner(R_mom_strong_st, dot(tau_mom_st * grad(v), u)) * dx
# L_mom_supg_unst = inner(R_mom_strong_unst, dot(tau_mom_unst * grad(v), u)) * dx
#
# L_mom_grad_div_st = tau_c_st * div(u) * div(v) * dx
# L_mom_grad_div_unst = tau_c_unst * div(u) * div(v) * dx
#
# L_mom_stab_st = L_mom_supg_st + L_mom_grad_div_st
# L_mom_stab_unst = L_mom_supg_unst + L_mom_grad_div_unst
#
## nu_tilda equation strong form residual and stabilization
# R_nt_strong_st = (
#    dot(u, grad(nt))
#    - cb1 * (1 - ft2) * S_tilda * nt
#    + (cw1 * fw - (cb1 / (kappa * kappa)) * ft2) * (nt / d_) * (nt / d_)
#    - (1 / sigma) * (div((nu + nt) * (grad(nt))) + (cb2 * inner(grad(nt), grad(nt))))
# )
#
# R_nt_strong_unst = R_nt_strong_st + ((nt - nt_1) / dt)
#
# L_nt_stab_st = inner(R_nt_strong_st, dot(tau_sa_st * grad(z), u)) * dx
# L_nt_stab_unst = inner(R_nt_strong_unst, dot(tau_sa_unst * grad(z), u)) * dx
#
# L = L_1 + L_2 + L_3 + L_mom_stab_st + L_SA + L_nt_stab_st  # Steady-state sim
# L_unst = L_1 + L_2 + L_3 + L_0 + L_mom_stab_unst + L_SA_unst + L_nt_stab_unst
L, L_unst = form_residual(mesh, up, vq, d_, u_1, nt_1, dx)


################ Set Solver Definition
petsc_options = {
    "snes_type": "newtonls",
    # "snes_linesearch_type": "secant",
    "snes_linesearch_type": "bt",
    "snes_linesearch_alpha": mu_1,
    "snes_linesearch_order": ls_order,
    "snes_atol": tol,
    "snes_rtol": tol,
    "snes_monitor": None,
    "snes_max_it": max_newt,
    "ksp_error_if_not_converged": True,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}

problem_RANS_steady = NonlinearProblem(
    L,
    up,
    bcs=BCs_main,
    petsc_options=petsc_options,
    petsc_options_prefix="RANS_Solve_steady",
)

problem_RANS_unsteady = NonlinearProblem(
    L_unst,
    up,
    bcs=BCs_main,
    petsc_options=petsc_options,
    petsc_options_prefix="RANS_Solve_unsteady",
)

# Loop over time until solution stops changing
ts_diff = Function(W)
if rank == 0:
    print("Starting pseudo time-stepping")
up_1 = up.x.array.copy()
for i in range(max_ts):
    if rank == 0:
        print("Starting time step:", i)
    # Solve unsteady problem
    problem_RANS_unsteady.solve()
    converged = problem_RANS_unsteady.solver.getConvergedReason()

    # Check if converged
    if converged > 0:
        # Check the relative change between iterations
        ts_diff.x.array[:] = up.x.array - up_1
        delta = la.norm(ts_diff.x) / la.norm(up.x)
        if rank == 0:
            print("The relative change is:", delta)

        # Proceed to steady solve if below tolerance
        if (delta < tol_exit) and (dt.value > dt_min_exit):
            break
        # Otherwise, increase dt and move to the next time step
        else:
            dt.value = min(dt.value * dt_increase_fac, dt_max)
            if rank == 0:
                print("Newton solver converged, increasing time step to dt=", dt.value)

            up_1 = up.x.array.copy()

            u_1.x.array[:] = up.x.array[V_map]
            nt_1.x.array[:] = up.x.array[D_map]

            u_1.x.scatter_forward()
            nt_1.x.scatter_forward()

    # Failed to converge, decrease time step
    else:
        dt.value /= dt_decrease_fac
        if rank == 0:
            print("Newton solver failed to converge, decreasing time step to", dt.value)

        assert dt.value > dt_min, f"dt dropped below the minimum value, exiting"

        up.x.array[:] = up_1
        up.x.scatter_forward()


# Solve a steady problem
print("Attempting steady Newton problem")
problem_RANS_steady.solve()
converged = problem_RANS_steady.solver.getConvergedReason()
num_iter = problem_RANS_steady.solver.getIterationNumber()
assert converged > 0, f"Solver did not converge, got {converged}."
print(
    f"Solver converged after {num_iter} iterations with converged reason {converged}."
)


################ Get fields
u_, p_, nt_ = (
    up.split()[0].collapse(),
    up.split()[1].collapse(),
    up.split()[2].collapse(),
)

################ Compute wall shear stress
dWall_bot = Measure("ds", domain=mesh, subdomain_data=fd, subdomain_id=ID_Wall_bot)
dWall_other = Measure("ds", domain=mesh, subdomain_data=fd, subdomain_id=ID_Wall_other)

n = FacetNormal(mesh)

t_rot_cw = as_vector((n[1], -n[0]))
t_flag = conditional(t_rot_cw[0] < 0, -1, 1)
t = t_flag * t_rot_cw
dutdn = dot(dot(grad(u), n), t)
# tau_wall_bot = form(nu * rho * dutdn * dWall_bot)
# tau_wall_eval_list_bot = mesh.comm.gather(assemble_scalar(tau_wall_bot), root=0)

tau_wall_bot_ufl = nu * rho * dutdn * (dWall_bot + dWall_other)
# tau_wall_bot_ufl = 0.5 * rho * inner(u, u) * dx

# if rank == 0:
#    tau_wall_eval = sum(tau_wall_eval_list_bot)
#    print(tau_wall_eval)

################ Compute coarse-space adjoint

# Define adjoint and derivatives
# dRdu_sym = derivative(L, up, du)  # Residual Jacobian
# dRdu_T_sym = adjoint(dRdu_sym)  # Swaps trial and test funcs
#
# dJdu_sym = derivative(tau_wall_bot_ufl, up, vq)

# Define adjoint BCs
# u_in_adj = Function(V_sub)
# u_in_adj.interpolate(noslip)
# bc_inlet_adj = dirichletbc(u_in_adj, in_dofs_v, W.sub(0))
# bc_inlet_nu_adj = dirichletbc(PETSc.ScalarType(0.0), in_dofs_nu, W.sub(2))
#
# bc_wall_other_adj = bc_wall_other
# bc_wall_other_nu_adj = bc_wall_other_nu
#
# bc_wall_bot_adj = bc_wall_bot
# bc_wall_bot_nu_adj = bc_wall_bot_nu
#
# BCs_adj = [
#    bc_inlet_adj,
#    bc_wall_other_adj,
#    bc_wall_bot_adj,
#    bc_inlet_nu_adj,
#    bc_wall_other_nu_adj,
#    bc_wall_bot_nu_adj,
# ]

BCs_adj = get_adjoint_BCs(mesh, W, V_sub, ID_In, ID_Wall_other, ID_Wall_bot, fdim, fd)

# Form adjoint problem
problem_adj = form_adjoint_prob(L, up, du, vq, tau_wall_bot_ufl)


# Solve the adjoint problem
# print("Solving adjoint problem")
# problem_adj = LinearProblem(
#    dRdu_T_sym,
#    -dJdu_sym,
#    bcs=BCs_adj,
#    petsc_options={
#        "ksp_type": "preonly",
#        "pc_type": "lu",
#        "pc_factor_mat_solver_type": "mumps",
#    },
#    petsc_options_prefix="Adjoint",
# )

lmbda_ = problem_adj.solve()

# Form fine space
U_el_fine = element(
    "Lagrange", mesh.basix_cell(), K + 2, shape=(mesh.geometry.dim,)
)  # Fine Velocity Element
P_el_fine = element("Lagrange", mesh.basix_cell(), K + 1)  # Fine Pressure Element
Nu_tilda_el_fine = element(
    "Lagrange", mesh.basix_cell(), K + 1
)  # Fine Working Viscosity Element

W_el_fine = mixed_element(
    [U_el_fine, P_el_fine, Nu_tilda_el_fine]
)  # Define Fine Mixed element
W_fine = functionspace(mesh, W_el_fine)  # Define Fine Mixed Function Space

# Interpolate adjoint onto the fine space
lmbda_coarse_on_fine_ = Function(W_fine)
lmbda_coarse_on_fine_.sub(0).interpolate(lmbda_.sub(0))
lmbda_coarse_on_fine_.sub(1).interpolate(lmbda_.sub(1))
lmbda_coarse_on_fine_.sub(2).interpolate(lmbda_.sub(2))
up.x.scatter_forward()

# Form fine space residual

########### Write fields
folder = Path("./tmp")
folder.mkdir(exist_ok=True, parents=True)
vtx_u = VTXWriter(
    mesh.comm,
    folder / ("Velocity" + "_.bp"),
    [u_],
    engine="BP4",
)
vtx_p = VTXWriter(
    mesh.comm,
    folder / ("Pressure" + "_.bp"),
    [p_],
    engine="BP4",
)

vtx_nu = VTXWriter(
    mesh.comm,
    folder / ("Working_Viscosity" + "_.bp"),
    [nt_],
    engine="BP4",
)

dist_func = Function(D)
dist_func.interpolate(Expression(d_, D.element.interpolation_points))
dist_func.x.scatter_forward()
vtx_d = VTXWriter(
    mesh.comm,
    folder / ("Distance" + "_.bp"),
    [dist_func],
    engine="BP4",
)

vtx_u.write(0.0)
vtx_p.write(0.0)
vtx_nu.write(0.0)
vtx_d.write(0.0)


# Adjoint
u_adj_, p_adj_, nt_adj_ = (
    lmbda_.split()[0].collapse(),
    lmbda_.split()[1].collapse(),
    lmbda_.split()[2].collapse(),
)

vtx_adj_u = VTXWriter(
    mesh.comm,
    folder / ("Adjoint_Velocity" + "_.bp"),
    [u_adj_],
    engine="BP4",
)
vtx_adj_p = VTXWriter(
    mesh.comm,
    folder / ("Adjoint_Pressure" + "_.bp"),
    [p_adj_],
    engine="BP4",
)

vtx_adj_nu = VTXWriter(
    mesh.comm,
    folder / ("Adjoint_Working_Viscosity" + "_.bp"),
    [nt_adj_],
    engine="BP4",
)

vtx_adj_u.write(0.0)
vtx_adj_p.write(0.0)
vtx_adj_nu.write(0.0)

u_adj_fine_, p_adj_fine_, nt_adj_fine_ = (
    lmbda_coarse_on_fine_.split()[0].collapse(),
    lmbda_coarse_on_fine_.split()[1].collapse(),
    lmbda_coarse_on_fine_.split()[2].collapse(),
)

vtx_adj_u_fine = VTXWriter(
    mesh.comm,
    folder / ("Adjoint_Velocity_fine" + "_.bp"),
    [u_adj_fine_],
    engine="BP4",
)
vtx_adj_p_fine = VTXWriter(
    mesh.comm,
    folder / ("Adjoint_Pressure_fine" + "_.bp"),
    [p_adj_fine_],
    engine="BP4",
)

vtx_adj_nu_fine = VTXWriter(
    mesh.comm,
    folder / ("Adjoint_Working_Viscosity_fine" + "_.bp"),
    [nt_adj_fine_],
    engine="BP4",
)

vtx_adj_u_fine.write(0.0)
vtx_adj_p_fine.write(0.0)
vtx_adj_nu_fine.write(0.0)


quit()
