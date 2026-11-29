from petsc4py import PETSc
import numpy as np
import ufl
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
    CellDiameter,
    as_vector,
    adjoint,
    conditional,
)
from basix.ufl import element, mixed_element
from dolfinx import la, default_scalar_type
from dolfinx.fem import (
    Constant,
    Expression,
    Function,
    dirichletbc,
    functionspace,
    locate_dofs_topological,
    form,
    assemble_scalar,
    assemble_vector,
    create_interpolation_data,
)
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from dolfinx.mesh import (
    refine,
    RefinementOption,
    compute_incident_entities,
    locate_entities_boundary,
    meshtags,
    GhostMode,
)
from dolfinx.io import XDMFFile, VTXWriter
from mpi4py import MPI
from pathlib import Path

################# MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()

################# Key Solver Parameters
tol = 1e-7  # Tolerance
K = 1  # Polynomial Degree (coarse). Fine adjoint uses K+1

################# Adaptation Parameters
n_adapt = 5  # Number of adaptation iterations
frac_refine = 0.10  # Fraction of cells to refine each iteration

################# Flow Parameters
Re = 5100
c_ref = 1.0
rho_ref = 1.0
vel_ref = 1.0
nu_ref = vel_ref * c_ref / Re
vel_in = vel_ref
nu_t_wall = 0.0

################# Pseudo Time-Stepping Parameters
dt0 = 1e-3  # Initial time step (first mesh)
dt0_warm = 1e0  # Initial time step on adapted meshes (warm start)
dt_min = 1e-7
dt_max = 1e20
dt_min_exit = 1e4
dt_increase_fac = 2.0
dt_decrease_fac = 5.0
max_ts = 150
tol_exit = 1e-3

################# Newton parameters
max_newt = 20
ls_order = 3
mu_1 = 1e-4

petsc_options = {
    "snes_type": "newtonls",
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
lu_options = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}

# Geometry of moin_backwards_step mesh -- CHECK these against your .geo
x_in, x_step, x_out = -10.0, 0.0, 20.0  # inlet, step face, outlet x
y_bot, y_floor, y_top = -1.0, 0.0, 5.0  # bottom wall, inlet floor (step top), top wall

# Boundary Tags
ID_In = 8
ID_Out = 9
ID_Wall_other = 10
ID_Wall_bot = 11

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


def inflow(x):
    # Fully developed 1/7-power turbulent channel profile over the inlet (y_floor..y_top)
    hc = 0.5 * (y_top - y_floor)
    yc = 0.5 * (y_top + y_floor)
    umax = (8.0 / 7.0) * vel_in
    ux = umax * np.clip(1.0 - np.abs(x[1] - yc) / hc, 0.0, 1.0) ** (1.0 / 7.0)
    return np.stack((ux, np.zeros_like(ux)))


def noslip(x):
    return np.stack((np.zeros(x.shape[1]), np.zeros(x.shape[1])))


def pprint(*args):
    if rank == 0:
        print(*args, flush=True)


################################################################
# Re-tag boundary facets geometrically (for refined meshes)
################################################################
def tag_facets(msh):
    fdim = msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, fdim + 1)
    tol_g = 1e-8
    markers = [
        (ID_In, lambda x: np.isclose(x[0], x_in)),
        (ID_Out, lambda x: np.isclose(x[0], x_out)),
        (ID_Wall_bot, lambda x: np.isclose(x[1], y_bot)),
        (
            ID_Wall_other,
            lambda x: (
                np.isclose(x[1], y_top)
                | (np.isclose(x[1], y_floor) & (x[0] <= x_step + tol_g))
                | (np.isclose(x[0], x_step) & (x[1] <= y_floor + tol_g))
            ),
        ),
    ]
    facets, values = [], []
    for tag, f in markers:
        fac = locate_entities_boundary(msh, fdim, f)
        facets.append(fac)
        values.append(np.full_like(fac, tag))
    facets = np.hstack(facets).astype(np.int32)
    values = np.hstack(values).astype(np.int32)
    order = np.argsort(facets)
    return meshtags(msh, fdim, facets[order], values[order])


################################################################
# Wall distance (Poisson)
################################################################
def compute_wall_distance(mesh, fd):
    tdim = mesh.topology.dim
    fdim = tdim - 1
    dx = Measure("dx", domain=mesh, metadata={"quadrature_degree": 6})

    D = functionspace(mesh, element("Lagrange", mesh.basix_cell(), K))
    d = TrialFunction(D)
    d_test = TestFunction(D)

    bcs = [
        dirichletbc(
            PETSc.ScalarType(0.0),
            locate_dofs_topological(D, fdim, fd.find(ID_Wall_other)),
            D,
        ),
        dirichletbc(
            PETSc.ScalarType(0.0),
            locate_dofs_topological(D, fdim, fd.find(ID_Wall_bot)),
            D,
        ),
    ]
    problem = LinearProblem(
        inner(grad(d), grad(d_test)) * dx,
        d_test * dx,
        bcs=bcs,
        petsc_options=lu_options,
        petsc_options_prefix="Poisson_distance",
    )
    phi_ = problem.solve()
    grad_phi_sq_ = inner(grad(phi_), grad(phi_))
    d_ = max_value(sqrt(grad_phi_sq_ + 2 * phi_) - sqrt(grad_phi_sq_), 1e-12)
    return d_, D


################################################################
# Build spaces, BCs, forms, functional for a given mesh and degree
################################################################
def build_problem(mesh, fd, Kp, d_):
    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, tdim)

    dx = Measure("dx", domain=mesh, metadata={"quadrature_degree": 6})

    # Mixed space
    U_el = element("Lagrange", mesh.basix_cell(), Kp + 1, shape=(mesh.geometry.dim,))
    P_el = element("Lagrange", mesh.basix_cell(), Kp)
    Nu_tilda_el = element("Lagrange", mesh.basix_cell(), Kp)
    W = functionspace(mesh, mixed_element([U_el, P_el, Nu_tilda_el]))

    du = TrialFunction(W)
    up = Function(W)
    u, p, nt = split(up)
    vq = TestFunction(W)
    v, q, z = split(vq)

    V_sub, V_map = W.sub(0).collapse()
    P_sub, P_map = W.sub(1).collapse()
    D_sub, D_map = W.sub(2).collapse()

    u_1 = Function(V_sub)
    nt_1 = Function(D_sub)

    # BC dofs
    in_dofs_v = locate_dofs_topological((W.sub(0), V_sub), fdim, fd.find(ID_In))
    in_dofs_nu = locate_dofs_topological(W.sub(2), fdim, fd.find(ID_In))
    wall_dofs_other_v = locate_dofs_topological(
        (W.sub(0), V_sub), fdim, fd.find(ID_Wall_other)
    )
    wall_dofs_other_nu = locate_dofs_topological(W.sub(2), fdim, fd.find(ID_Wall_other))
    wall_dofs_bot_v = locate_dofs_topological(
        (W.sub(0), V_sub), fdim, fd.find(ID_Wall_bot)
    )
    wall_dofs_bot_nu = locate_dofs_topological(W.sub(2), fdim, fd.find(ID_Wall_bot))

    # Primal BCs
    u_in = Function(V_sub)
    u_in.interpolate(inflow)
    u_wall = Function(V_sub)
    u_wall.interpolate(noslip)
    nu_t_in = Constant(mesh, default_scalar_type(3 * nu_ref))

    bc_wall_other = dirichletbc(u_wall, wall_dofs_other_v, W.sub(0))
    bc_wall_bot = dirichletbc(u_wall, wall_dofs_bot_v, W.sub(0))
    bc_wall_other_nu = dirichletbc(
        PETSc.ScalarType(nu_t_wall), wall_dofs_other_nu, W.sub(2)
    )
    bc_wall_bot_nu = dirichletbc(
        PETSc.ScalarType(nu_t_wall), wall_dofs_bot_nu, W.sub(2)
    )

    BCs_main = [
        dirichletbc(u_in, in_dofs_v, W.sub(0)),
        bc_wall_other,
        bc_wall_bot,
        dirichletbc(nu_t_in, in_dofs_nu, W.sub(2)),
        bc_wall_other_nu,
        bc_wall_bot_nu,
    ]

    # Adjoint BCs (same dofs, zero values)
    BCs_adj = [
        dirichletbc(u_wall, in_dofs_v, W.sub(0)),
        bc_wall_other,
        bc_wall_bot,
        dirichletbc(PETSc.ScalarType(0.0), in_dofs_nu, W.sub(2)),
        bc_wall_other_nu,
        bc_wall_bot_nu,
    ]

    # Constants
    iden = Identity(2)
    nu = Constant(mesh, default_scalar_type(nu_ref))
    rho = Constant(mesh, default_scalar_type(rho_ref))
    dt = Constant(mesh, default_scalar_type(dt0))

    # SA terms
    X = nt / nu
    fv1 = (X * X * X) / (X * X * X + cv1 * cv1 * cv1)
    nu_turb = nt * fv1
    Omega = abs(u[1].dx(0) - u[0].dx(1))
    ft2 = ct3 * exp(-ct4 * X * X)
    fv2 = 1 - (X / (1 + X * fv1))
    S_tilda = max_value(Omega + (nt / (kappa * kappa * d_ * d_)) * fv2, 0.3 * Omega)
    S_safe = max_value(S_tilda, 1e-12)
    r = min_value((nt / (S_safe * kappa * kappa * d_ * d_)), 10)
    g = r + cw2 * ((r**6) - r)
    fw = g * ((1 + cw3**6) / (g**6 + cw3**6)) ** (1 / 6)

    L_SA_0 = ((nt - nt_1) / dt) * z * dx
    L_SA_1 = dot(u, grad(nt)) * z * dx
    L_SA_2 = -cb1 * (1 - ft2) * S_tilda * nt * z * dx
    L_SA_3 = (cw1 * fw - (cb1 / (kappa * kappa)) * ft2) * (nt / d_) * (nt / d_) * z * dx
    L_SA_4 = (1 / sigma) * inner((nu + nt) * grad(nt), grad(z)) * dx
    L_SA_5 = -(1 / sigma) * (cb2 * inner(grad(nt), grad(nt))) * z * dx
    L_SA = L_SA_1 + L_SA_2 + L_SA_3 + L_SA_4 + L_SA_5
    L_SA_unst = L_SA + L_SA_0

    # NS
    L_0 = inner(u - u_1, v) / dt * dx
    L_1 = div(u) * q * dx
    L_2 = (
        dot(dot(u, nabla_grad(u)), v) * dx
        + 1.0 / 2.0 * dot(div(u) * u, v) * dx
        - (1.0 / rho) * p * div(v) * dx
    )
    L_3 = (
        (nu + nu_turb)
        * inner(
            nabla_grad(u) + nabla_grad(u).T - 2.0 / 3.0 * div(u) * iden, nabla_grad(v)
        )
        * dx
    )

    # SUPG / grad-div
    h = CellDiameter(mesh)
    mag_u = sqrt(inner(u, u) + 1e-12)
    tau_mom_unst = (
        (2 / dt) ** 2 + (2 * mag_u / h) ** 2 + (4 * (nu + nu_turb) / (h * h)) ** 2
    ) ** (-1 / 2)
    tau_mom_st = ((2 * mag_u / h) ** 2 + (4 * (nu + nu_turb) / (h * h)) ** 2) ** (
        -1 / 2
    )
    tau_c = 0.5 * h * mag_u
    tau_sa_unst = (
        (2 / dt) ** 2 + (2 * mag_u / h) ** 2 + (4 * ((nu + nt) / sigma) / (h * h)) ** 2
    ) ** (-1 / 2)
    tau_sa_st = ((2 * mag_u / h) ** 2 + (4 * ((nu + nt) / sigma) / (h * h)) ** 2) ** (
        -1 / 2
    )

    R_mom_strong_st = div(
        outer(u, u)
        + (1.0 / rho) * p * iden
        - (nu + nu_turb) * (grad(u) + grad(u).T - (2.0 / 3.0) * div(u) * iden)
    )
    R_mom_strong_unst = ((u - u_1) / dt) + R_mom_strong_st

    L_mom_stab_st = (
        inner(R_mom_strong_st, dot(tau_mom_st * grad(v), u)) * dx
        + tau_c * div(u) * div(v) * dx
    )
    L_mom_stab_unst = (
        inner(R_mom_strong_unst, dot(tau_mom_unst * grad(v), u)) * dx
        + tau_c * div(u) * div(v) * dx
    )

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

    L = L_1 + L_2 + L_3 + L_mom_stab_st + L_SA + L_nt_stab_st
    L_unst = L_1 + L_2 + L_3 + L_0 + L_mom_stab_unst + L_SA_unst + L_nt_stab_unst

    # Wall shear functional
    dWall_bot = Measure("ds", domain=mesh, subdomain_data=fd, subdomain_id=ID_Wall_bot)
    dWall_other = Measure(
        "ds", domain=mesh, subdomain_data=fd, subdomain_id=ID_Wall_other
    )
    n = FacetNormal(mesh)
    t_rot_cw = as_vector((n[1], -n[0]))
    t_flag = conditional(t_rot_cw[0] < 0, -1, 1)
    t = t_flag * t_rot_cw
    dutdn = dot(dot(grad(u), n), t)
    J_ufl = nu * rho * dutdn * (dWall_bot + dWall_other)

    return dict(
        mesh=mesh,
        W=W,
        du=du,
        up=up,
        vq=vq,
        u_1=u_1,
        nt_1=nt_1,
        V_sub=V_sub,
        P_sub=P_sub,
        D_sub=D_sub,
        V_map=V_map,
        P_map=P_map,
        D_map=D_map,
        BCs_main=BCs_main,
        BCs_adj=BCs_adj,
        dt=dt,
        L=L,
        L_unst=L_unst,
        J=J_ufl,
    )


################################################################
# Primal solve: pseudo time-stepping, then steady Newton
################################################################
def solve_primal(F, dt_start):
    up, u_1, nt_1, dt = F["up"], F["u_1"], F["nt_1"], F["dt"]
    V_map, D_map = F["V_map"], F["D_map"]

    problem_steady = NonlinearProblem(
        F["L"],
        up,
        bcs=F["BCs_main"],
        petsc_options=petsc_options,
        petsc_options_prefix="RANS_Solve_steady",
    )
    problem_unsteady = NonlinearProblem(
        F["L_unst"],
        up,
        bcs=F["BCs_main"],
        petsc_options=petsc_options,
        petsc_options_prefix="RANS_Solve_unsteady",
    )

    # u_1, nt_1 from current guess
    u_1.x.array[:] = up.x.array[V_map]
    nt_1.x.array[:] = up.x.array[D_map]
    u_1.x.scatter_forward()
    nt_1.x.scatter_forward()

    dt.value = dt_start
    ts_diff = Function(F["W"])
    up_1 = up.x.array.copy()
    pprint("Starting pseudo time-stepping")
    for i in range(max_ts):
        pprint("Starting time step:", i)
        problem_unsteady.solve()
        converged = problem_unsteady.solver.getConvergedReason()

        if converged > 0:
            ts_diff.x.array[:] = up.x.array - up_1
            delta = la.norm(ts_diff.x) / la.norm(up.x)
            pprint("The relative change is:", delta)

            if (delta < tol_exit) and (dt.value > dt_min_exit):
                break
            else:
                dt.value = min(dt.value * dt_increase_fac, dt_max)
                pprint("Newton solver converged, increasing time step to dt=", dt.value)
                up_1 = up.x.array.copy()
                u_1.x.array[:] = up.x.array[V_map]
                nt_1.x.array[:] = up.x.array[D_map]
                u_1.x.scatter_forward()
                nt_1.x.scatter_forward()
        else:
            dt.value /= dt_decrease_fac
            pprint(
                "Newton solver failed to converge, decreasing time step to", dt.value
            )
            assert dt.value > dt_min, "dt dropped below the minimum value, exiting"
            up.x.array[:] = up_1
            up.x.scatter_forward()

    pprint("Attempting steady Newton problem")
    problem_steady.solve()
    converged = problem_steady.solver.getConvergedReason()
    assert converged > 0, f"Solver did not converge, got {converged}."
    pprint(
        f"Steady solve converged after {problem_steady.solver.getIterationNumber()} its"
    )


def eval_scalar(J):
    return comm.allreduce(assemble_scalar(form(J)), op=MPI.SUM)


################################################################
# Mesh-to-mesh transfer of a mixed solution (warm start)
################################################################
def transfer_solution(F_old, F_new):
    cells = np.arange(
        F_new["mesh"].topology.index_map(F_new["mesh"].topology.dim).size_local
        + F_new["mesh"].topology.index_map(F_new["mesh"].topology.dim).num_ghosts,
        dtype=np.int32,
    )
    for i, key in enumerate(["V_sub", "P_sub", "D_sub"]):
        f_old = F_old["up"].sub(i).collapse()
        f_new = Function(F_new[key])
        data = create_interpolation_data(F_new[key], F_old[key], cells, padding=1e-14)
        f_new.interpolate_nonmatching(f_old, cells, data)
        F_new["up"].sub(i).interpolate(f_new)
    F_new["up"].x.scatter_forward()


################################################################
# Read initial mesh
################################################################
with XDMFFile(comm, "make_bstep_mesh/moin_backwards_step.xdmf", "r") as xdmf:
    mesh = xdmf.read_mesh(name="Grid", ghost_mode=GhostMode.none)
mesh.topology.create_connectivity(mesh.topology.dim, mesh.topology.dim - 1)
with XDMFFile(comm, "make_bstep_mesh/moin_backwards_step_facets.xdmf", "r") as xdmf:
    fd = xdmf.read_meshtags(mesh, name="Grid")
mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

folder = Path("./tmp")
folder.mkdir(exist_ok=True, parents=True)

history = []  # (num dofs, J_H, J_corrected, sum|eta|)
F_prev = None

for it in range(n_adapt + 1):
    tdim = mesh.topology.dim
    pprint(f"\n========== Adaptation iteration {it} ==========")

    ############ Coarse problem
    d_, D = compute_wall_distance(mesh, fd)
    F = build_problem(mesh, fd, K, d_)

    if F_prev is None:
        # Uniform IC
        u_ic = Function(F["V_sub"])
        u_ic.interpolate(
            lambda x: np.stack((np.full(x.shape[1], vel_in), np.zeros(x.shape[1])))
        )
        nt_ic = Function(F["D_sub"])
        nt_ic.interpolate(lambda x: np.full(x.shape[1], 3 * nu_ref))
        F["up"].sub(0).interpolate(u_ic)
        F["up"].sub(2).interpolate(nt_ic)
        F["up"].x.scatter_forward()
        solve_primal(F, dt0)
    else:
        transfer_solution(F_prev, F)
        solve_primal(F, dt0_warm)

    J_H = eval_scalar(F["J"])
    ndofs = F["W"].dofmap.index_map.size_global * F["W"].dofmap.index_map_bs
    pprint(f"J_H = {J_H:.10e}, DOFs = {ndofs}")

    ############ Fine (K+1) problem: inject coarse solution
    Ff = build_problem(mesh, fd, K + 1, d_)
    for i, key in enumerate(["V_sub", "P_sub", "D_sub"]):
        Ff["up"].sub(i).interpolate(F["up"].sub(i).collapse())
    Ff["up"].x.scatter_forward()

    ############ Fine adjoint (linear solve only)
    pprint("Solving fine-space adjoint")
    dRdu_T_f = adjoint(derivative(Ff["L"], Ff["up"], Ff["du"]))
    dJdu_f = derivative(Ff["J"], Ff["up"], Ff["vq"])
    problem_adj = LinearProblem(
        dRdu_T_f,
        -dJdu_f,
        bcs=Ff["BCs_adj"],
        petsc_options=lu_options,
        petsc_options_prefix="Adjoint_fine",
    )
    lmbda_f = problem_adj.solve()

    # Global estimate with full fine adjoint (same quantity as your script's action(L_fine, lmbda_fine))
    dJ_full = eval_scalar(ufl.action(Ff["L"], lmbda_f))
    pprint(f"Global estimate R_f(u_H)(lambda_f) = {dJ_full:.10e}")

    ############ Cell error indicators: eta_K = R_f(u_H)(w * lambda_f)
    DG0 = functionspace(mesh, ("DG", 0))
    w = TestFunction(DG0)
    # lambda_f - I_H lambda_f (fine -> coarse -> fine)
    lmbda_H = Function(F["W"])
    for i in range(3):
        lmbda_H.sub(i).interpolate(lmbda_f.sub(i).collapse())
    lmbda_H.x.scatter_forward()
    lmbda_Hf = Function(Ff["W"])
    for i in range(3):
        lmbda_Hf.sub(i).interpolate(lmbda_H.sub(i).collapse())
    lmbda_Hf.x.scatter_forward()
    dlmbda = Function(Ff["W"])
    dlmbda.x.array[:] = lmbda_f.x.array - lmbda_Hf.x.array

    eta_form = form(ufl.replace(Ff["L"], {Ff["vq"]: w * dlmbda}))
    eta_vec = assemble_vector(eta_form)
    eta_vec.scatter_reverse(la.InsertMode.add)
    eta_vec.scatter_forward()

    n_own = mesh.topology.index_map(tdim).size_local
    cell_dofs = DG0.dofmap.list[:n_own, 0]
    eta_cells = eta_vec.array[cell_dofs]  # signed, owned cells

    dJ_est = comm.allreduce(np.sum(eta_cells), op=MPI.SUM)
    sum_abs = comm.allreduce(np.sum(np.abs(eta_cells)), op=MPI.SUM)
    pprint(f"Estimated J - J_H = {dJ_est:.4e}, J_corrected = {J_H + dJ_est:.10e}")
    pprint(f"Sum |eta_K| = {sum_abs:.4e}")
    history.append((ndofs, J_H, J_H + dJ_est, sum_abs))

    ############ Write output
    u_, nt_ = F["up"].sub(0).collapse(), F["up"].sub(2).collapse()
    with VTXWriter(comm, folder / f"Velocity_{it}.bp", [u_], engine="BP4") as vtx:
        vtx.write(0.0)
    with VTXWriter(
        comm, folder / f"Working_Viscosity_{it}.bp", [nt_], engine="BP4"
    ) as vtx:
        vtx.write(0.0)
    eta_out = Function(DG0, name="eta")
    eta_out.x.array[:] = np.abs(eta_vec.array)
    with XDMFFile(comm, folder / f"eta_{it}.xdmf", "w") as xdmf:
        xdmf.write_mesh(mesh)
        xdmf.write_function(eta_out)

    if it == n_adapt:
        break

    ############ Mark: top frac_refine of cells by |eta| (global threshold)
    abs_eta = np.abs(eta_cells)
    all_eta = comm.gather(abs_eta, root=0)
    if rank == 0:
        all_eta = np.sort(np.concatenate(all_eta))[::-1]
        n_mark = max(1, int(frac_refine * all_eta.size))
        thresh = all_eta[n_mark - 1]
    else:
        thresh = None
    thresh = comm.bcast(thresh, root=0)
    marked_cells = np.where(abs_eta >= thresh)[0].astype(np.int32)

    ############ Refine
    mesh.topology.create_entities(1)
    edges = compute_incident_entities(mesh.topology, marked_cells, tdim, 1)
    new_mesh, parent_cell, parent_facet = refine(
        mesh, edges, option=RefinementOption.parent_cell_and_facet
    )
    new_mesh.topology.create_entities(tdim - 1)
    new_fd = tag_facets(new_mesh)
    new_mesh.topology.create_connectivity(tdim, tdim - 1)
    new_mesh.topology.create_connectivity(tdim - 1, tdim)

    n_cells_new = comm.allreduce(
        new_mesh.topology.index_map(tdim).size_local, op=MPI.SUM
    )
    pprint(f"Refined: {n_cells_new} cells")

    F_prev = F
    mesh, fd = new_mesh, new_fd

############ Summary
if rank == 0:
    print("\n  DOFs          J_H               J_corrected       sum|eta|")
    for ndofs, JH, Jc, s in history:
        print(f"{ndofs:8d}  {JH: .10e}  {Jc: .10e}  {s:.4e}")
    np.savetxt(
        folder / "adapt_history.txt",
        np.array(history),
        header="ndofs J_H J_corrected sum_abs_eta",
    )
