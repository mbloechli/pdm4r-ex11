from ctypes.wintypes import PSIZE
from dataclasses import dataclass, field
from doctest import debug
from typing import Union

import cvxpy as cvx
from dg_commons import PlayerName
from dg_commons.seq import DgSampledSequence
from dg_commons.sim.models.obstacles_dyn import DynObstacleState
from dg_commons.sim.models.spaceship import SpaceshipCommands, SpaceshipState
from dg_commons.sim.models.spaceship_structures import (
    SpaceshipGeometry,
    SpaceshipParameters,
)
from numpy import ndarray
from zmq import XPUB_MANUAL_LAST_VALUE

from pdm4ar.exercises.ex11.discretization import *
from pdm4ar.exercises_def.ex09 import goal
from pdm4ar.exercises_def.ex11.goal import DockingTarget

from pdm4ar.exercises_def.ex11.utils_params import PlanetParams, SatelliteParams

# custom imports
import math
from time import time
from dg_commons.sim.models.obstacles import StaticObstacle
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

debugging = False
def debug_print(*args):
    if debugging:
        print(*args)

@dataclass(frozen=True)
class SolverParameters:
    """
    Definition space for SCvx parameters in case SCvx algorithm is used.
    Parameters can be fine-tuned by the user.
    """

    # Cvxpy solver parameters
    solver: str = "ECOS"  # specify solver to use
    verbose_solver: bool = False  # if True, the optimization steps are shown
    max_iterations: int = 100  # max algorithm iterations

    # SCVX parameters (Add paper reference)
    lambda_nu: float = 1e5  # slack variable weight
    weight_p: NDArray = field(default_factory=lambda: 10 * np.array([[1.0]]).reshape((1, -1)))  # weight for final time

    tr_radius: float = 5  # initial trust region radius
    min_tr_radius: float = 1e-4  # min trust region radius
    max_tr_radius: float = 100  # max trust region radius
    rho_0: float = 0.0  # trust region 0
    rho_1: float = 0.25  # trust region 1
    rho_2: float = 0.9  # trust region 2
    alpha: float = 2.0  # div factor trust region update
    beta: float = 3.2  # mult factor trust region update

    # Discretization constants
    K: int = 50  # number of discretization steps
    N_sub: int = 5  # used inside ode solver inside discretization
    stop_crit: float = 1e-5  # Stopping criteria constant


class SpaceshipPlanner:
    """
    Feel free to change anything in this class.
    """

    planets: dict[PlayerName, PlanetParams]
    satellites: dict[PlayerName, SatelliteParams]
    spaceship: SpaceshipDyn
    sg: SpaceshipGeometry
    sp: SpaceshipParameters
    params: SolverParameters
    map_borders: StaticObstacle

    # Simpy variables
    x: spy.Matrix
    u: spy.Matrix
    p: spy.Matrix

    n_x: int
    n_u: int
    n_p: int

    X_bar: NDArray
    U_bar: NDArray
    p_bar: NDArray

    goal: NDArray

    def __init__(
        self,
        planets: dict[PlayerName, PlanetParams],
        satellites: dict[PlayerName, SatelliteParams],
        sg: SpaceshipGeometry,
        sp: SpaceshipParameters,
        map_borders: StaticObstacle,
        dockingTarget: DockingTarget = None,
    ):
        """
        Pass environment information to the planner.
        """
        self.planets = planets
        self.satellites = satellites
        self.sg = sg
        self.sp = sp
        self.map_borders = map_borders
        self.dockingTarget = dockingTarget
        self.safety_distance = sg.l_f + sg.l_c
        self.satellite_positions = None

        if dockingTarget:
            psi_dock = self.dockingTarget.target.psi
            dock_width = self.dockingTarget.pos_tol + self.dockingTarget.add_land_space
            self.dock_safety_offset = self.sg.l_r + self.sg.l_t_half
            self.dock_safety_width = self.safety_distance + dock_width / 1.9
            self.dock_center = self.dockingTarget.target.as_ndarray()[0:2]

            diff = dockingTarget.offset + 0.3
            if self.dock_safety_offset < self.dock_safety_width:
                diff += self.dock_safety_width - self.dock_safety_offset
            offset = np.array([-diff, 0])
            rotation_matrix = np.array([
                [np.cos(psi_dock), -np.sin(psi_dock)],
                [np.sin(psi_dock), np.cos(psi_dock)]
            ])
            self.dock_center += rotation_matrix @ offset

        # Solver Parameters
        self.params = SolverParameters()

        # Spaceship Dynamics
        self.spaceship = SpaceshipDyn(self.sg, self.sp)

        # Discretization Method
        # self.integrator = ZeroOrderHold(self.Spaceship, self.params.K, self.params.N_sub)
        self.integrator = FirstOrderHold(self.spaceship, self.params.K, self.params.N_sub)

        # Variables
        self.variables = self._get_variables()

        # Problem Parameters
        self.problem_parameters = self._get_problem_parameters()

        # Constraints
        constraints = self._get_constraints()

        # Objective
        objective = self._get_objective()

        # Cvx Optimisation Problem
        self.problem = cvx.Problem(objective, constraints)

        if debugging:
            self.fig, self.axs = plt.subplots(1, 3, figsize=(15, 5))
            self.plot_colors = ["r", "g", "b", "c", "m", "y", "k", "purple"]
            self.init_plot()
            if dockingTarget:
            # Plot red Xs for landing constraints
                dock_p1 = self.dock_center + dock_width * np.array([np.cos(psi_dock+ np.pi/2), np.sin(psi_dock+ np.pi/2)])
                dock_p2 = self.dock_center - dock_width * np.array([np.cos(psi_dock + np.pi/2), np.sin(psi_dock + np.pi/2)])
                self.axs[0].plot([dock_p1[0], dock_p2[0]], [dock_p1[1], dock_p2[1]], 'r', label="Docking Line")
                # Draw line with angle psi_dock from dock_center
                dock_circle = plt.Circle(self.dock_center, self.dock_safety_width, color='r', alpha=0.3, label="Docking Area")
                self.axs[0].add_patch(dock_circle)
            self.fig.savefig(r"/workspaces/student-group-pdm4ar-2024hs-ex11-git-help-1/src/pdm4ar/exercises/ex11/plot.svg")


    def compute_trajectory(
        self, init_trajectory: NDArray, t_f: float, fixed_time: float = 0.0
    ) -> tuple[DgSampledSequence[SpaceshipCommands], DgSampledSequence[SpaceshipState]]:
        """
        Compute a trajectory from init_state to goal_state.
        """

        #
        # TODO: Implement SCvx algorithm or comparable
        #
        init_state = init_trajectory[:, 0]
        goal_state = init_trajectory[0:6, -1]

        self.goal = goal_state

        # Set initial and goal states
        self.init_state = init_state
        self.goal_state = goal_state
        self.problem_parameters["init_state"].value = init_state
        self.problem_parameters["goal_state"].value = goal_state

        # Calculate minimum time, realistic time and maximum time
        dx = goal_state[0] - init_state[0]
        dy = goal_state[1] - init_state[1]
        direct_distance = math.sqrt(dx**2 + dy**2)
        manhattan_distance = dx + dy
        min_time = 2 * math.sqrt(direct_distance * self.sp.m_v / self.sp.thrust_limits[1])
        realistic_time = 2 * math.sqrt(manhattan_distance * self.sp.m_v / self.sp.thrust_limits[1])
        self.problem_parameters["min_time"].value = min_time
        self.problem_parameters["max_time"].value = realistic_time * 5

        # self.params.tr_radius = self.params.tr_radius
        self.problem_parameters["tr_radius"].value = self.params.tr_radius
        last_nonlinear_cost = None
        converged = False
        min_trust_region_reached = False
        inf_count = 0

        # Initialize collection list with the initial_guess
        accepted_solutions = [self.initial_guess(init_trajectory, t_f)]

        for iteration in range(self.params.max_iterations):
            if min_trust_region_reached:
                break
            if inf_count > 5:
                break
            
            if debugging:
                t0_it = time()
                print("-" * 50)
                print(f"SCvx Iteration {iteration + 1}/{self.params.max_iterations}")
                print("-" * 50)

                # Perform convexification
                t0_tm = time()

            # find solution with lowest error
            error_list = [solution["error"] for solution in accepted_solutions]
            index = -1  # error_list.index(min(error_list))  # "+1" because .index() starts counting from 1 instead of 0
            self.p_bar = accepted_solutions[index]["p"]  # testing for satellites
            self._convexification(accepted_solutions[index])
            if self.satellites:
                self.precompute_satellite_positions(accepted_solutions[index]["p"][0])
            # print("Time for convexification", time() - t0_tm, "s")

            while True:
                try:
                    error = self.problem.solve(verbose=self.params.verbose_solver, solver=self.params.solver)
                    print("Cost value: ", error)
                except cvx.SolverError:
                    print(f"SolverError: {self.params.solver} failed to solve the problem.")

                # Update trajectory for the next iteration
                if error == np.inf or error == -np.inf:
                    inf_count += 1
                    print("stop")
                    break

                # get solution
                solution = {
                    "X": self.variables["X"].value,
                    "U": self.variables["U"].value,
                    "p": self.variables["p"].value,
                    # "nu": self.variables["nu"].value,
                    # "mu": self.variables["mu"].value,
                    "error": error,
                }

                X_nl = self.integrator.integrate_nonlinear_piecewise(solution["X"], solution["U"], solution["p"])

                linear_cost_dynamics = np.linalg.norm(self.variables["nu"].value, 1)
                nonlinear_cost_dynamics = np.linalg.norm(solution["X"] - X_nl, 1)

                linear_cost_constraints = self.get_linear_cost()  # as per example
                nonlinear_cost_constraints = self.get_nonlinear_cost(X=solution["X"], U=solution["U"])  # as per example

                linear_cost = linear_cost_dynamics + linear_cost_constraints  # J
                nonlinear_cost = nonlinear_cost_dynamics + nonlinear_cost_constraints  # L

                if last_nonlinear_cost is None:
                    last_nonlinear_cost = nonlinear_cost
                    accepted_solutions.append(solution)
                    break

                actual_change = last_nonlinear_cost - nonlinear_cost  # delta_J
                predicted_change = last_nonlinear_cost - linear_cost  # delta_L

                if debugging:
                    print("")
                    print(f"Linear cost: {linear_cost:.6f}     Nonlinear cost: {nonlinear_cost:.6f}")
                    print(f"Last nonlinear cost: {last_nonlinear_cost:.6f}")
                    print(
                        f"Linear cost dynamics: {linear_cost_dynamics:.6f}     Nonlinear cost dynamics: {nonlinear_cost:.6f}"
                    )
                    print(
                        f"Linear cost constraints: {linear_cost_constraints:.6f}     Nonlinear cost constraints: {nonlinear_cost_constraints:.6f}"
                    )
                    print("")
                    print(f"Actual change: {actual_change:.6f}     Predicted change: {predicted_change:.6f}")
                    print("")
                    print("Final time", solution["p"])
                    print("")

                if abs(predicted_change) < self.params.stop_crit:
                    converged = True
                    break
                else:
                    tr_radius = self.problem_parameters["tr_radius"].value
                    rho = actual_change / predicted_change
                    if rho < self.params.rho_0:
                        # reject solution
                        tr_radius /= self.params.alpha
                        if tr_radius <= self.params.min_tr_radius:
                            debug_print("Minimum trust region reached, aborting calculation")
                            min_trust_region_reached = True
                            break
                        debug_print(f"Trust region too large. Solving again with radius={tr_radius}")

                    else:
                        # accept solution
                        accepted_solutions.append(solution)

                        debug_print("Solution accepted.")

                        if rho < self.params.rho_1:
                            debug_print("Decreasing radius.")
                            tr_radius /= self.params.alpha
                        elif rho >= self.params.rho_2:
                            debug_print("Increasing radius.")
                            tr_radius *= self.params.beta

                        if tr_radius > self.params.max_tr_radius:  # uncomment for correct implementation
                            tr_radius = self.params.max_tr_radius
                        if tr_radius < self.params.min_tr_radius:
                            tr_radius = self.params.min_tr_radius

                        self.problem_parameters["tr_radius"].value = tr_radius

                        last_nonlinear_cost = nonlinear_cost
                        break

                if tr_radius > self.params.max_tr_radius:
                    tr_radius = self.params.max_tr_radius
                if tr_radius < self.params.min_tr_radius:
                    tr_radius = self.params.min_tr_radius

                self.problem_parameters["tr_radius"].value = tr_radius
                debug_print("-" * 50)

            # print("")
            # print("Time for iteration", time() - t0_it, "s")
            # print("")

            if converged:
                print("Converged after ", iteration + 1, " iterations.")
                break

        if not converged and not min_trust_region_reached:
            print("Maximum number of iterations reached without convergence.")

        # Return best iteration's commands and states
        # Save solution p and nu for debugging
        error_list = [solution["error"] for solution in accepted_solutions]
        index = error_list.index(min(error_list))  # "+1" because .index() starts counting from 1 instead of 0
        index = -1
        print("Best iteration:", index, "Best optimization error:", error_list[index])
        debug_print("List of iteration errors:", error_list)
        solution_cmds, solution_states = self._extract_seq_from_array(accepted_solutions[index], self.params.K)

        if debugging:
            self.update_plot(
                accepted_solutions[index]["X"].T,
                accepted_solutions[index]["U"].T,
                np.linspace(0, accepted_solutions[index]["p"][0], self.params.K),
            )
            self.fig.savefig(r"/workspaces/student-group-pdm4ar-2024hs-ex11-git-help-1/src/pdm4ar/exercises/ex11/plot.svg")
            plt.close(self.fig)

        return solution_cmds, solution_states

    def initial_guess(self, X: NDArray, t_f: float) -> dict:
        """
        Define initial guess for SCvx.
        Input:
        X: NDArray
        Output:
        initial_guess: prelimenary spaceship states
        t_f: prelimenary finish time
        """
        K = self.params.K

        if X is None:
            X = np.zeros((self.spaceship.n_x, K))
            X[7, :] = self.sp.m_v

        if t_f is None:
            init_state = X[:, 0]
            goal_state = X[:, -1]

            dx = goal_state[0] - init_state[0]
            dy = goal_state[1] - init_state[1]
            manhattan_distance = dx + dy
            t_f = 2 * math.sqrt(manhattan_distance * self.sp.m_v / self.sp.thrust_limits[1])

        initial_guess = {
            "X": X,
            "U": np.zeros((self.spaceship.n_u, K)),
            "p": np.array([t_f]),
            # "nu": np.zeros((self.spaceship.n_x, K)),
            # "mu": np.zeros((len(self.planets), K)),
            "error": np.Inf,
        }

        return initial_guess

    def _set_goal(self):
        """
        Sets goal for SCvx.
        """
        self.goal = cvx.Parameter((6, 1))
        pass

    def _get_variables(self) -> dict:
        """
        Define optimisation variables for SCvx.
        """
        variables = {
            "X": cvx.Variable((self.spaceship.n_x, self.params.K)),
            "U": cvx.Variable((self.spaceship.n_u, self.params.K)),
            "p": cvx.Variable(self.spaceship.n_p, nonneg=True),
            "nu": cvx.Variable((self.spaceship.n_x, self.params.K)),
            "mu": cvx.Variable((len(self.planets) + len(self.satellites) + 3, self.params.K)),
        }

        return variables

    def _get_problem_parameters(self) -> dict:
        """
        Define problem parameters for SCvx.
        """
        problem_parameters = {
            "init_state": cvx.Parameter(self.spaceship.n_x),
            "goal_state": cvx.Parameter(self.spaceship.n_x - 2),
            "A_bar": cvx.Parameter((self.spaceship.n_x * self.spaceship.n_x, self.params.K - 1)),
            "B_plus_bar": cvx.Parameter((self.spaceship.n_x * self.spaceship.n_u, self.params.K - 1)),
            "B_minus_bar": cvx.Parameter((self.spaceship.n_x * self.spaceship.n_u, self.params.K - 1)),
            "F_bar": cvx.Parameter((self.spaceship.n_x, self.params.K - 1)),
            "r_bar": cvx.Parameter((self.spaceship.n_x, self.params.K - 1)),
            "min_time": cvx.Parameter(nonneg=True),
            "max_time": cvx.Parameter(nonneg=True),
            "tr_radius": cvx.Parameter(nonneg=True),
            "X_bar": cvx.Parameter((self.spaceship.n_x, self.params.K)),
            "U_bar": cvx.Parameter((self.spaceship.n_u, self.params.K)),
            "p_bar": cvx.Parameter(self.spaceship.n_p, nonneg=True),
            # ...
        }
        if self.satellites:
            problem_parameters["satellite_positions"] = cvx.Parameter((2 * len(self.satellites), self.params.K))

        return problem_parameters

    def _get_constraints(self) -> list[cvx.Constraint]:
        """
        Define constraints for SCvx.
        """
        constraints = []
        X, U, p = (
            self.variables["X"],
            self.variables["U"],
            self.variables["p"],
        )
        nu, mu = self.variables["nu"], self.variables["mu"]
        X_bar = self.problem_parameters["X_bar"]
        U_bar = self.problem_parameters["U_bar"]
        p_bar = self.problem_parameters["p_bar"]
        K = self.params.K
        n_x = self.spaceship.n_x
        n_u = self.spaceship.n_u

        # constraints.append(p == self.problem_parameters["fixed_time"])


        # Initial and Goal state constraint
        constraints.append(X[:, 0] == self.problem_parameters["init_state"])
        constraints.append(X[0:6, -1] == self.problem_parameters["goal_state"])
        constraints.append(U[:, 0] == 0)
        constraints.append(U[:, -1] == 0)

        # Dynamics constraints
        for k in range(K - 1):
            A_bar_k = cvx.reshape(self.problem_parameters["A_bar"][:, k], (n_x, n_x))
            B_plus_bar_k = cvx.reshape(self.problem_parameters["B_plus_bar"][:, k], (n_x, n_u))
            B_minus_bar_k = cvx.reshape(self.problem_parameters["B_minus_bar"][:, k], (n_x, n_u))
            F_bar_k = self.problem_parameters["F_bar"][:, k]
            r_bar_k = self.problem_parameters["r_bar"][:, k]

            constraints.append(
                self.variables["X"][:, k + 1]
                == A_bar_k @ self.variables["X"][:, k]
                + B_minus_bar_k @ self.variables["U"][:, k]
                + B_plus_bar_k @ self.variables["U"][:, k + 1]
                + F_bar_k * self.variables["p"]
                + r_bar_k
                + self.variables["nu"][:, k]
            )
        # linearized obstacles
        # for j, planet in enumerate(self.planets.values()):
        #     p = np.array(planet.center)
        #     r = planet.radius + self.sg.l_r
        #     for k in range(K):
        #         lhs = (X_bar[0:2, k] - p) / (cvx.norm((X_bar[0:2, k] - p)) + 1e-6) @ (X[0:2, k] - p)
        #         constraints += [r - lhs <= mu[j, k]]
        # constraints += [r - cvx.vstack(lhs) <= cvx.reshape(mu[j], (50, 1))]

        # Obstacles constraints
        for i, planet in enumerate(self.planets.values()):
            x_planet, y_planet = planet.center
            r_planet = planet.radius
            r_planet += (
                self.safety_distance
            )  # TODO: if angle of spaceship to direct line to planet is calculated, this distance can be lowered accordingly

            # for k in range(self.params.K):
            #     x_k = X_bar[0, k]  # x-coordinate of X_bar
            #     y_k = X_bar[1, k]  # y-coordinate of X_bar

            #     # Linearized constraint
            #     linearized_constraint = (
            #         2 * (x_k - x_planet) * (X[0, k] + mu[i, k] - x_k)
            #         + 2 * (y_k - y_planet) * (X[1, k] + mu[i, k] - y_k)
            #         >= r_planet**2 - (x_k - x_planet) ** 2 - (y_k - y_planet) ** 2
            #     )

            #     constraints.append(linearized_constraint)

            # Linearized constraint
            linearized_constraint = [
                2 * (X_bar[0, k] - x_planet) * (X[0, k] + mu[i, k] - X_bar[0, k])
                + 2 * (X_bar[1, k] - y_planet) * (X[1, k] + mu[i, k] - X_bar[1, k])
                + (X_bar[0, k] - x_planet) ** 2 + (X_bar[1, k] - y_planet) ** 2
            for k in range(self.params.K)]
            constraints += [cvx.vstack(linearized_constraint) >=  r_planet**2]


        # Map constraints
        constraints.append(X[0, :] >= self.map_borders.shape.bounds[0] - self.safety_distance)
        constraints.append(X[1, :] >= self.map_borders.shape.bounds[1] - self.safety_distance)
        constraints.append(X[0, :] <= self.map_borders.shape.bounds[2] + self.safety_distance)
        constraints.append(X[1, :] <= self.map_borders.shape.bounds[3] + self.safety_distance)

        # Dock constraints
        if self.dockingTarget:
            # Plot red Xs for landing constraints
            x_dock, y_dock = self.dock_center
            print("Dock center:", x_dock, y_dock)
            
            r_dock = self.dock_safety_width
            # TODO: if angle of spaceship to direct line to planet is calculated, this distance can be lowered accordingly

            for k in range(self.params.K):
                x_k = X_bar[0, k]  # x-coordinate of X_bar
                y_k = X_bar[1, k]  # y-coordinate of X_bar

                # Linearized constraint
                linearized_constraint = (
                    2 * (x_k - x_dock) * (X[0, k] + mu[-1, k] - x_k)
                    + 2 * (y_k - y_dock) * (X[1, k] + mu[-1, k] - y_k)
                    >= r_dock**2 - (x_k - x_dock) ** 2 - (y_k - y_dock) ** 2
                )

                constraints.append(linearized_constraint)

        # Satellites
        if self.satellites:
            for i, satellite in enumerate(self.satellites.values()):
                x_satellite = self.problem_parameters["satellite_positions"][2 * i]
                y_satellite = self.problem_parameters["satellite_positions"][2 * i + 1]
                r_satellite = (
                    satellite.radius + self.safety_distance
                )  # TODO: if angle of spaceship to direct line to planet is calculated, this distance can be lowered accordingly

                for k in range(self.params.K):
                    x_k = X_bar[0, k]  # x-coordinate of X_bar
                    y_k = X_bar[1, k]  # y-coordinate of X_bar

                    # Linearized constraint
                    linearized_constraint = (
                        2 * (x_k - x_satellite[k]) * (X[0, k] + mu[i, k] - x_k)
                        + 2 * (y_k - y_satellite[k]) * (X[1, k] + mu[i, k] - y_k)
                        >= r_satellite**2 - (x_k - x_satellite[k]) ** 2 - (y_k - y_satellite[k]) ** 2
                    )
                    constraints.append(linearized_constraint)

        # Input and state bounds
        constraints.append(cvx.abs(U[0, :]) <= self.spaceship.sp.thrust_limits[1])
        constraints.append(cvx.abs(U[1, :]) <= self.sp.ddelta_limits[1])
        constraints.append(cvx.abs(X[6, :]) <= self.sp.delta_limits[1])
        constraints.append(X[7, :] >= self.sp.m_v)

        # Constrain the search space to reduce calculation time
        constraints.append(self.variables["p"] >= self.problem_parameters["min_time"])
        constraints.append(self.variables["p"] <= self.problem_parameters["max_time"])

        # Trust region:
        du = U - U_bar
        dx = X - X_bar
        ds = p - p_bar
        constraints += [cvx.norm(dx, 1) + cvx.norm(du, 1) + cvx.norm(ds, 1) <= self.problem_parameters["tr_radius"]]

        return constraints

    def precompute_satellite_positions(self, t_f: float):
        # assume there is only one planet -> TODO name.split("/")[0]
        # (marc) I think we can safely assume that, as it's written in the task description
        for i, planet in enumerate(self.planets.values()):
            x_planet = planet.center[0]
            y_planet = planet.center[1]

        satellite_positions = []
        for satellite_name, satellite_params in self.satellites.items():
            orbit_radius = satellite_params.orbit_r
            tau = satellite_params.tau
            omega = satellite_params.omega

            ts = np.linspace(0, t_f, self.params.K)
            satellite_positions += [
                x_planet + orbit_radius * np.cos(tau + omega * ts),
                y_planet + orbit_radius * np.sin(tau + omega * ts),
            ]

        self.problem_parameters["satellite_positions"].value = np.array(satellite_positions)
        self.satellite_positions = np.array(satellite_positions)

    def _get_objective(self) -> Union[cvx.Minimize, cvx.Maximize]:
        """
        Define objective for SCvx.
        """
        X, U, p = self.variables["X"], self.variables["U"], self.variables["p"]
        nu, mu = self.variables["nu"], self.variables["mu"]
        # Minimize time and nu
        nu_cost = cvx.norm(nu, 1)
        mu_cost = cvx.norm(mu, 1)
        smoothness = cvx.norm(U[:, 1:] - U[:, :-1], 1)

        # First derivative (change in control inputs)
        first_derivative = U[:, 1:] - U[:, :-1]
        first_derivative_penalty = cvx.norm(first_derivative, 1)

        # Second derivative (rate of change of control input change)
        second_derivative = U[:, 2:] - 2 * U[:, 1:-1] + U[:, :-2]
        second_derivative_penalty = cvx.norm(second_derivative, 1)

        # Third derivative (rate of change of second derivative)
        third_derivative = second_derivative[:, 1:] - second_derivative[:, :-1]
        third_derivative_penalty = cvx.norm(third_derivative, 1)

        # Fourth derivative (rate of change of third derivative)
        fourth_derivative = third_derivative[:, 1:] - third_derivative[:, :-1]
        fourth_derivative_penalty = cvx.norm(fourth_derivative, 1)

        # Combine all penalties into one objective term
        weights = [1, 0, 0, 0]
        smoothness_penalty = (
            weights[0] * first_derivative_penalty +
            weights[1] * second_derivative_penalty +
            weights[2] * third_derivative_penalty +
            weights[3] * fourth_derivative_penalty
        )

        objective = self.params.weight_p * p[0]
        objective += self.params.lambda_nu * (nu_cost + mu_cost)
        # objective += smoothness * 1e3
        objective += smoothness_penalty * 1e3

        return cvx.Minimize(objective)

    def _convexification(self, accepted_solution: dict):
        """
        Perform convexification step, i.e. Linearization and Discretization
        and populate Problem Parameters.
        """
        # ZOH
        # A_bar, B_bar, F_bar, r_bar = self.integrator.calculate_discretization(self.X_bar, self.U_bar, self.p_bar)
        # FOH
        A_bar, B_plus_bar, B_minus_bar, F_bar, r_bar = self.integrator.calculate_discretization(
            accepted_solution["X"], accepted_solution["U"], accepted_solution["p"]
        )

        # Flatten the matrices for storage in problem parameters
        self.problem_parameters["A_bar"].value = A_bar
        self.problem_parameters["B_plus_bar"].value = B_plus_bar
        self.problem_parameters["B_minus_bar"].value = B_minus_bar
        self.problem_parameters["F_bar"].value = F_bar
        self.problem_parameters["r_bar"].value = r_bar
        self.problem_parameters["X_bar"].value = accepted_solution["X"]
        self.problem_parameters["U_bar"].value = accepted_solution["U"]
        self.problem_parameters["p_bar"].value = accepted_solution["p"]
        # ...

    def _check_convergence(self) -> bool:
        """
        Check convergence of SCvx.
        """

        pass

    def _update_trust_region(self):
        """
        Update trust region radius.
        """
        pass

    @staticmethod
    def _extract_seq_from_array(
        solution: dict, K: int
    ) -> tuple[DgSampledSequence[SpaceshipCommands], DgSampledSequence[SpaceshipState]]:
        """
        Example of how to create a DgSampledSequence from numpy arrays and timestamps.
        """
        # Create timestamps
        finish_time = solution["p"][0]
        ts = np.linspace(0, finish_time, num=K).tolist()

        # Convert spaceship control inputs into DgSampledSequence
        thrust = solution["U"][0, :]
        ddelta = solution["U"][1, :]
        cmds_list = [SpaceshipCommands(f, dd) for f, dd in zip(thrust, ddelta)]
        mycmds = DgSampledSequence[SpaceshipCommands](timestamps=ts, values=cmds_list)

        # Convert spaceship states into DgSampledSequence
        npstates = solution["X"].T
        states = [SpaceshipState(*v) for v in npstates]
        mystates = DgSampledSequence[SpaceshipState](timestamps=ts, values=states)
        return mycmds, mystates

    def get_linear_cost(self):
        cost = 0
        for j in range(self.variables["mu"].shape[0]):
            cost += np.linalg.norm(self.variables["mu"][j, :].value)
        return cost

    def get_nonlinear_cost(self, X, U=None):
        cost = 0
        for obst in self.planets.values():
            vector_to_obstacle = X[0:2, :].T - np.array(obst.center)
            dist_to_obstacle = np.linalg.norm(vector_to_obstacle, 2, axis=1)
            is_violated = dist_to_obstacle < obst.radius + self.safety_distance
            violation = obst.radius + self.safety_distance - dist_to_obstacle
            cost += np.linalg.norm(is_violated * violation)

        if self.satellites:
            # Loop over time steps
            for k in range(X.shape[1]):  # X is the trajectory (state over time)
                ship_position = X[0:2, k]  # Spaceship position at timestep k
                
                # Check against all satellites
                for i, satellite in enumerate(self.satellites.values()):
                    x_satellite = self.satellite_positions[2 * i][k]
                    y_satellite = self.satellite_positions[2 * i + 1][k]
                    satellite_position = np.array([x_satellite, y_satellite])  # Satellite position at time k * dt
                    vector_to_satellite = ship_position - satellite_position
                    dist_to_satellite = np.linalg.norm(vector_to_satellite, 2)
                    
                    # Check if there's a violation
                    if dist_to_satellite < satellite.radius + self.safety_distance:
                        violation = satellite.radius + self.safety_distance - dist_to_satellite
                        cost += np.linalg.norm(violation)

        if self.dockingTarget:
            vector_to_obstacle = X[0:2, :].T - np.array(self.dock_center)
            dist_to_obstacle = np.linalg.norm(vector_to_obstacle, 2, axis=1)
            is_violated = dist_to_obstacle < self.dock_safety_width
            violation = self.dock_safety_width - dist_to_obstacle
            cost += np.linalg.norm(is_violated * violation)
        return cost

    def init_plot(self):
        # 1st Subplot: Environment with trajectory
        self.axs[0].set_title("Environment and Trajectory")
        self.axs[0].set_xlabel("X")
        self.axs[0].set_ylabel("Y")
        self.axs[0].set_aspect("equal", adjustable="datalim")
        (self.trajectory_line,) = self.axs[0].plot([], [], label="Trajectory")
        self.orientation_quivers = self.axs[0].quiver([], [], [], [], angles="xy", scale_units="xy", scale=1)

        # Add planets to the environment
        for planet_name, planet in self.planets.items():
            self.axs[0].add_patch(plt.Circle(planet.center, planet.radius, color="blue", alpha=0.3, label=planet_name))
        self.axs[0].legend()

        # 2nd Subplot: State variables
        self.axs[1].set_title("State Variables")
        self.axs[1].set_xlabel("Time")
        self.axs[1].set_ylabel("State")
        self.state_lines = [
            self.axs[1].plot([], [], label=f"State {i}", linestyle="--", color=self.plot_colors[i])[0] for i in range(8)
        ]
        self.axs[1].legend()

        # 3rd Subplot: Control inputs
        self.axs[2].set_title("Control Inputs")
        self.axs[2].set_xlabel("Time")
        self.axs[2].set_ylabel("Input")
        self.input_lines = [self.axs[2].plot([], [], label=lbl)[0] for lbl in ["Thrust (F)", "Steering Rate (ddelta)"]]
        self.axs[2].legend()

        # Show the plots
        # plt.ion()  # Enable interactive mode
        # plt.show()

    def update_plot(self, states, commands, timestamps):
        # Unpack positions and orientations
        x = [state[0] for state in states]
        y = [state[1] for state in states]
        psi = [state[2] for state in states]

        # 1st Subplot: Update trajectory
        self.trajectory_line.set_data(x, y)
        self.axs[0].relim()
        self.axs[0].autoscale_view()
        # Update orientation arrows every 5 steps
        # quiver_idx = range(0, len(x), 5)
        # self.orientation_quivers.set_offsets(np.c_[x[quiver_idx], y[quiver_idx]])
        # self.orientation_quivers.set_UVC(np.cos(psi[quiver_idx]), np.sin(psi[quiver_idx]))

        # 2nd Subplot: Update state variables
        for i, line in enumerate(self.state_lines):
            state_data = [state[i] for state in states]
            line.set_data(timestamps, state_data)
        self.axs[1].relim()
        self.axs[1].autoscale_view()

        # 3rd Subplot: Update control inputs
        thrust = [cmd[0] for cmd in commands]
        ddelta = [cmd[1] for cmd in commands]
        self.input_lines[0].set_data(timestamps, thrust)
        self.input_lines[1].set_data(timestamps, ddelta)
        self.axs[2].relim()
        self.axs[2].autoscale_view()

        # Refresh the plots
        # plt.draw()
        # # plt.pause(0.001)
