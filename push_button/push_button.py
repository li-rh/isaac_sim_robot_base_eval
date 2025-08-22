
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.api.scenes.scene import Scene
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.stage import get_stage_units
from isaacsim.core.utils.string import find_unique_string_name

from omni.isaac.franka import Franka, KinematicsSolver

from isaacsim.core.utils.rotations import euler_to_rot_matrix, rot_matrix_to_quat, euler_angles_to_quat
class PushButton(ABC, BaseTask):
    """[summary]

    Args:
        name (str): [description]
        botton_initial_position (Optional[np.ndarray], optional): [description]. Defaults to None.
        botton_initial_orientation (Optional[np.ndarray], optional): [description]. Defaults to None.
        target_position (Optional[np.ndarray], optional): [description]. Defaults to None.
        botton_size (Optional[np.ndarray], optional): [description]. Defaults to None.
        offset (Optional[np.ndarray], optional): [description]. Defaults to None.
    """

    def __init__(
        self,
        name: str,
        botton_initial_position: Optional[np.ndarray] = None,
        botton_initial_orientation: Optional[np.ndarray] = None,
        target_position: Optional[np.ndarray] = None,
        botton_size: Optional[np.ndarray] = None,
        offset: Optional[np.ndarray] = None,
    ) -> None:
        BaseTask.__init__(self, name=name, offset=offset)
        self._camera = None
        self._robot = None
        self._target_botton = None
        self._botton = None
        self._botton_initial_position = botton_initial_position
        self._botton_initial_orientation = botton_initial_orientation
        self._target_position = target_position
        self._botton_size = botton_size
        if self._botton_size is None:
            self._botton_size = np.array([0.0515, 0.0515, 0.0515]) / get_stage_units()
        if self._botton_initial_position is None:
            self._botton_initial_position = np.array([1, 0.3, 0.3]) / get_stage_units()
        if self._botton_initial_orientation is None:
            self._botton_initial_orientation = euler_angles_to_quat(np.array([0, 0, 180]), degrees=True, extrinsic=False)
        if self._target_position is None:
            self._target_position = np.array([-0.3, -0.3, 0]) / get_stage_units()
            self._target_position[2] = self._botton_size[2] / 2.0
        self._target_position = self._target_position + self._offset
        return

    # def set_up_scene(self, scene: Scene) -> None:
    #     """[summary]

    #     Args:
    #         scene (Scene): [description]
    #     """
    #     super().set_up_scene(scene)
    #     scene.add_default_ground_plane()
    #     botton_prim_path = find_unique_string_name(
    #         initial_name="/World/Cube", is_unique_fn=lambda x: not is_prim_path_valid(x)
    #     )
    #     botton_name = find_unique_string_name(initial_name="cube", is_unique_fn=lambda x: not self.scene.object_exists(x))
    #     self._botton = scene.add(
    #         DynamicCuboid(
    #             name=botton_name,
    #             position=self._botton_initial_position,
    #             orientation=self._botton_initial_orientation,
    #             prim_path=botton_prim_path,
    #             scale=self._botton_size,
    #             size=1.0,
    #             # color=np.array([0, 0, 1]),
    #             color=np.array([np.random.uniform(0, 1), np.random.uniform(0, 1), 1]),
    #         )
    #     )
    #     self._task_objects[self._botton.name] = self._botton
    #     self._robot = self.set_robot()
    #     scene.add(self._robot)
    #     self._task_objects[self._robot.name] = self._robot
    #     self._move_task_objects_to_their_frame()
    #     # self._scene = scene
    #     return

    @abstractmethod
    def set_robot(self) -> None:
        raise NotImplementedError

    def set_params(
        self,
        botton_position: Optional[np.ndarray] = None,
        botton_orientation: Optional[np.ndarray] = None,
        target_position: Optional[np.ndarray] = None,
    ) -> None:
        if target_position is not None:
            self._target_position = target_position
        if botton_position is not None or botton_orientation is not None:
            self._botton.set_local_pose(translation=botton_position, orientation=botton_orientation)
        return

    def get_params(self) -> dict:
        params_representation = dict()
        position, orientation = self._botton.get_local_pose()
        params_representation["botton_position"] = {"value": position, "modifiable": True}
        params_representation["botton_orientation"] = {"value": orientation, "modifiable": True}
        params_representation["target_position"] = {"value": self._target_position, "modifiable": True}
        params_representation["botton_name"] = {"value": self._botton.name, "modifiable": False}
        params_representation["robot_name"] = {"value": self._robot.name, "modifiable": False}
        params_representation["botton_prim_path"] = {"value": self._botton.prim_path, "modifiable": False}
        params_representation["camera_name"] = {"value": self._camera.name, "modifiable": False}
        return params_representation

    def get_observations(self) -> dict:
        """[summary]

        Returns:
            dict: [description]
        """
        joints_state = self._robot.get_joints_state()
        botton_position, botton_orientation = self._botton.get_local_pose()
        end_effector_position, _ = self._robot.end_effector.get_local_pose()
        return {
            self._botton.name: {
                "position": botton_position,
                "orientation": botton_orientation,
                "target_position": self._target_position,
            },
            self._robot.name: {
                "joint_positions": joints_state.positions,
                "end_effector_position": end_effector_position,
            },
        }

    def pre_step(self, time_step_index: int, simulation_time: float) -> None:
        """[summary]

        Args:
            time_step_index (int): [description]
            simulation_time (float): [description]
        """
        return

    def post_reset(self) -> None:
        from isaacsim.robot.manipulators.grippers.parallel_gripper import ParallelGripper

        if isinstance(self._robot.gripper, ParallelGripper):
            self._robot.gripper.set_joint_positions(self._robot.gripper.joint_opened_positions)
        return

    def calculate_metrics(self) -> dict:
        """[summary]"""
        raise NotImplementedError

    def is_done(self) -> bool:
        """[summary]"""
        raise NotImplementedError
