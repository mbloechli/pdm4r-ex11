from dataclasses import dataclass
from mimetypes import init
from typing import Sequence

from dg_commons import DgSampledSequence, PlayerName
from dg_commons.sim import SimObservations, InitSimObservations
from dg_commons.sim.agents import Agent
from dg_commons.sim.goals import PlanningGoal
from dg_commons.sim.models.obstacles import StaticObstacle
from dg_commons.sim.models.obstacles_dyn import DynObstacleState
from dg_commons.sim.models.spaceship import SpaceshipCommands, SpaceshipState
from dg_commons.sim.models.spaceship_structures import SpaceshipGeometry, SpaceshipParameters

from pdm4ar.exercises.ex11.planner import SpaceshipPlanner
from pdm4ar.exercises_def.ex11.goal import SpaceshipTarget, DockingTarget
from pdm4ar.exercises_def.ex11.utils_params import PlanetParams, SatelliteParams

# custom imports
import numpy as np
import math
# import cProfile


@dataclass(frozen=True)
class MyAgentParams:
    """
    You can for example define some agent parameters.
    """

    my_tol: float = 0.1


class SpaceshipAgent(Agent):
    """
    This is the PDM4AR agent.
    Do *NOT* modify this class name
    Do *NOT* modify the naming of the existing methods and input/output types.
    """

    init_state: SpaceshipState
    satellites: dict[PlayerName, SatelliteParams]
    planets: dict[PlayerName, PlanetParams]
    goal_state: DynObstacleState

    cmds_plan: DgSampledSequence[SpaceshipCommands]
    state_traj: DgSampledSequence[SpaceshipState]
    myname: PlayerName
    planner: SpaceshipPlanner
    goal: PlanningGoal
    static_obstacles: Sequence[StaticObstacle]
    sg: SpaceshipGeometry
    sp: SpaceshipParameters

    def __init__(
        self,
        init_state: SpaceshipState,
        satellites: dict[PlayerName, SatelliteParams],
        planets: dict[PlayerName, PlanetParams],
    ):
        """
        Initializes the agent.
        This method is called by the simulator only before the beginning of each simulation.
        Provides the SpaceshipAgent with information about its environment, i.e. planet and satellite parameters and its initial position.
        """
        self.init_state = init_state
        self.satellites = satellites
        self.planets = planets

    def on_episode_init(self, init_sim_obs: InitSimObservations):
        """
        This method is called by the simulator only at the beginning of each simulation.
        We suggest to compute here an initial trajectory/node graph/path, used by your planner to navigate the environment.

        Do **not** modify the signature of this method.
        """
        dockingTarget = None

        self.myname = init_sim_obs.my_name
        self.sg = init_sim_obs.model_geometry
        self.sp = init_sim_obs.model_params
        assert isinstance(init_sim_obs.goal, SpaceshipTarget | DockingTarget)
        if isinstance(init_sim_obs.goal, DockingTarget):
            print("DockingTarget")
            dockingTarget = init_sim_obs.goal
        self.goal_state = init_sim_obs.goal.target

        # Following code is not from TAs, but already custom and open for change
        static_obstacles = init_sim_obs.dg_scenario.static_obstacles
        for obstacle in static_obstacles:
            if obstacle.shape.geom_type == "LineString":
                self.map_borders = obstacle

        self.planner = SpaceshipPlanner(
            planets=self.planets, satellites=self.satellites, sg=self.sg, sp=self.sp, map_borders=self.map_borders, dockingTarget=dockingTarget
        )

        # Create initial trajectory
        K = 50  # Beware that this parameter must be the same as inside planner.py
        init_state = self.init_state.as_ndarray()
        goal_state = self.goal_state.as_ndarray()
        initial_trajectory = np.linspace(
            start=init_state,
            stop=goal_state.tolist() + [0, self.sp.m_v],
            num=K,
            axis=1,
        )

        # Create educated guess for possible finish time
        dx = goal_state[0] - init_state[0]
        dy = goal_state[1] - init_state[1]
        manhattan_distance = dx + dy
        realistic_time = 2 * math.sqrt(manhattan_distance * self.sp.m_v / self.sp.thrust_limits[1])
        t_f = realistic_time
        print(f"Realistic time: {t_f}")

        # profiler = cProfile.Profile()
        # profiler.enable()
        self.cmds_plan, self.state_traj = self.planner.compute_trajectory(initial_trajectory, t_f)
        # profiler.disable()
        # profiler.print_stats(sort='cumtime')
        # self.final_time = self.state_traj.timestamps()[-1]

    def get_commands(self, sim_obs: SimObservations) -> SpaceshipCommands:
        """
        This method is called by the simulator at every simulation time step. (0.1 sec)
        We suggest to perform two tasks here:
         - Track the computed trajectory (open or closed loop)
         - Plan a new trajectory if necessary
         (e.g., our tracking is deviating from the desired trajectory, the obstacles are moving, etc.)


        Do **not** modify the signature of this method.
        """
        current_state = sim_obs.players[self.myname].state
        expected_state = self.state_traj.at_interp(sim_obs.time)
        # Check if we are close to the goal
        # if self.final_time - sim_obs.time < 2:
        #     self.cmds_plan, self.state_traj = self.planner.compute_trajectory(initial_trajectory, t_f)
        #     return cmds
        #
        # TODO: Implement scheme to replan
        #

        # ZeroOrderHold
        # cmds = self.cmds_plan.at_or_previous(sim_obs.time)
        # FirstOrderHold
        cmds = self.cmds_plan.at_interp(sim_obs.time)

        return cmds
