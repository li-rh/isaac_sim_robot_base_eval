import os
import math
import random
import json
import time
import cv2
import numpy as np

from isaacsim import SimulationApp
# 初始化仿真应用
# "headless": False 表示会显示图形界面
simulation_app = SimulationApp({"headless": False})
import omni.kit.actions.core
from omni.isaac.core import World
from omni.isaac.core.objects import DynamicCuboid, FixedCuboid
from omni.isaac.core.utils.numpy import rotations as rot_utils
from isaacsim.core.utils.rotations import euler_to_rot_matrix, rot_matrix_to_quat, euler_angles_to_quat

from omni.isaac.sensor import Camera

from franka_modify import Franka
from kinematics_solver import KinematicsSolver
from push_button_controller import PushButtonController

# 假设这些函数存在于一个名为 rotations.py 的本地模块中
# from rotations import euler_angles_to_quat, euler_to_rot_matrix, rot_matrix_to_quat


from push_button import PushButton
# from isaacsim.core.api.tasks.pick_place import PickPlace
from isaacsim.core.utils.string import find_unique_string_name
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.api.scenes.scene import Scene
from typing import Optional

from omni.isaac.core.utils import prims
from omni.isaac.core.prims import XFormPrim

from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.articulations import Articulation

from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.prims import SingleXFormPrim

class FrankaPushButton(PushButton):
    def __init__(
        self,
        name: str = "franka_push_button",
        botton_initial_position: Optional[np.ndarray] = None,
        botton_initial_orientation: Optional[np.ndarray] = None,
        target_position: Optional[np.ndarray] = None,
        botton_size: Optional[np.ndarray] = None,
        offset: Optional[np.ndarray] = None,
        cameras_num: Optional[int] = 3,
    ) -> None:
        super().__init__(
            name=name,
            botton_initial_position=botton_initial_position,
            botton_initial_orientation=botton_initial_orientation,
            target_position=target_position,
            botton_size=botton_size,
            offset=offset,
        )
        self.cameras_num = cameras_num
        return
    def set_robot(self) -> Franka:
        """[summary]

        Returns:
            Franka: [description]
        """
        # print("set_robot", '*'*30)
        franka_prim_path = find_unique_string_name(
            initial_name="/World/Franka", is_unique_fn=lambda x: not is_prim_path_valid(x)
        )
        franka_robot_name = find_unique_string_name(
            initial_name="my_franka", is_unique_fn=lambda x: not self.scene.object_exists(x)
        )
        return Franka(prim_path=franka_prim_path, name=franka_robot_name)
    def set_up_scene(self, scene: Scene) -> None:
        """[summary]

        Args:
            scene (Scene): [description]
        """
        super().set_up_scene(scene)
        scene.add_default_ground_plane()
        bottons_prim_path = find_unique_string_name(
            initial_name="/World/Botton_", is_unique_fn=lambda x: not is_prim_path_valid(x)
        )
        bottons_name = find_unique_string_name(initial_name="bottons", is_unique_fn=lambda x: not self.scene.object_exists(x))
        # self._botton = scene.add(
        #     DynamicCuboid(
        #         name=bottons_name,
        #         position=self._botton_initial_position,
        #         orientation=self._botton_initial_orientation,
        #         prim_path=bottons_prim_path,
        #         scale=self._botton_size,
        #         size=1.0,
        #         color=np.array([0, 0, 1]),
        #     )
        # )

        # prims.create_prim(
        #     prim_path=bottons_prim_path,
        #     prim_type="Xform", # 创建一个Xform作为容器
        #     position=self._botton_initial_position - np.array([0.7, 0, 0.3]),
        #     orientation=self._botton_initial_orientation,
        #     # scale=[0.7, 0.6 , 0.9],
        #     # usd_path="/home/ppp/Code/robot_base_eval/push_button/button99.usd" # 通过 usd_path 参数引用外部USD文件
        #     usd_path="/home/ppp/isaacsim_assets/Assets/Isaac/4.5/Isaac/Props/Mounts/ThorlabsTable/table_instanceable.usd"
        # )
        
        # 返回一个指向已创建prim的XFormPrim对象，
        # 以便场景可以识别和管理它。
        # self._botton = XFormPrim(
        #             prim_path=bottons_prim_path,
        #             name=bottons_name
        #         )

        # scene.add(self._botton)
        ###方法一，没办法读取经过物理变化之后的位置
        prims.create_prim(
            prim_path=bottons_prim_path,
            prim_type="Xform", # 创建一个Xform作为容器
            position=self._botton_initial_position,
            orientation=self._botton_initial_orientation,
            # scale=[0.7, 0.6 , 0.9],
            usd_path="/home/ppp/Code/robot_base_eval/push_button/button99.usd" # 通过 usd_path 参数引用外部USD文件
            # usd_path="/home/ppp/Code/robot_base_eval/push_button/table_button.usd"
        )
        
        # 返回一个指向已创建prim的XFormPrim对象，
        # 以便场景可以识别和管理它。
        self._botton = XFormPrim(
                    prim_path=bottons_prim_path,
                    name=bottons_name
                )

        scene.add(self._botton)

        ## 方法2, AttributeError: 'NoneType' object has no attribute 'is_homogeneous'
        # add_reference_to_stage(usd_path="./button.usd" , prim_path=bottons_prim_path)
        # self._botton = Articulation(
        #                         prim_path=bottons_prim_path,
        #                         name= bottons_name,
        #                         position=self._botton_initial_position,
        #                         orientation = self._botton_initial_orientation,
        #                         # scale = np.array(size)
        #                         )
        # scene.add(self._botton)

        ## 方法3
        # add_reference_to_stage(usd_path="./button.usd" , prim_path=bottons_prim_path)
        # self._botton = SingleRigidPrim(
        #     prim_path=bottons_prim_path, 
        #     name=bottons_name,
        #     position=self._botton_initial_position,
        #     orientation = self._botton_initial_orientation,
        #     )
        # scene.add(self._botton)


        ## 方法4
        # add_reference_to_stage(usd_path="/home/ppp/Code/robot_base_eval/buttonaa.usd" , prim_path=bottons_prim_path)
        # self._botton = scene.add(
        #     XFormPrim(
        #         prim_path=bottons_prim_path,
        #         name=bottons_name,
        #         position=self._botton_initial_position,
        #         orientation=self._botton_initial_orientation,
        #         scale = np.array([1,1,1])
        #     )
        # )

        ## 位置读取

        # xform_prim = XFormPrim(prim_path=bottons_prim_path + "/botton")
        # world_pose = xform_prim.get_world_pose()
        # print("botton 世界位置:", world_pose)
        # print("botton 本地位置：", xform_prim.get_local_pose())

        # xform_prim = XFormPrim(prim_path=bottons_prim_path + "/button_SLDASM")
        # print("button_SLDASM 世界位置:", xform_prim.get_world_pose())
        # print("button_SLDASM 本地位置：", xform_prim.get_local_pose())

        # xform_prim = XFormPrim(prim_path=bottons_prim_path)
        # print("世界位置:", xform_prim.get_world_pose())
        # print("本地位置：", xform_prim.get_local_pose())
        

        self._task_objects[self._botton.name] = self._botton
        self._robot = self.set_robot()
        scene.add(self._robot)

        # print("robot 世界位置:", self._robot.get_world_pose())
        # print("robot 本地位置：", self._robot.get_local_pose())
        self._task_objects[self._robot.name] = self._robot
        self._task_objects[self._botton.name] = self._botton

        x_offset = 0.5
        y_offset = 0
        z_offset = 0.2
        lookat_x, lookat_y, lookat_z = self._robot.get_world_pose()[0]

        lookat_x += x_offset
        lookat_y += y_offset
        lookat_z += z_offset

        for i in range(self.cameras_num):
            camera_x = lookat_x + 4 + random.uniform(-0.5, 0.5)
            camera_y = lookat_y + 0 + random.uniform(-0.8, 0.8)
            camera_z = lookat_z + 2.5 + random.uniform(-0.3, 0.3)
            camera_roll = -np.arctan2(camera_y - lookat_y, camera_z - lookat_z)
            camera_pitch = np.arctan2(camera_x - lookat_x, camera_z - lookat_z)
            camera_yaw = np.arctan2(camera_y - lookat_y, camera_x - lookat_x - 1.5) + np.deg2rad(90)

            camera_prim_path = find_unique_string_name(
                initial_name="/World/camera"+str(i), is_unique_fn=lambda x: not is_prim_path_valid(x)
            )
            camera_name = find_unique_string_name(initial_name="camera"+str(i), is_unique_fn=lambda x: not self.scene.object_exists(x))
            camera = Camera(
                prim_path=camera_prim_path,
                name=camera_name,
                position=np.array([camera_x, camera_y, camera_z]),
                frequency=20,
                resolution=(256, 256),
                # 不要在这里设置 orientation， 这里可能是用的 world 坐标系，需要用set_world_pose()来指定使用usd坐标系，才是我们一般认为的旋转（以相机为中心）
                # orientation=euler_angles_to_quat(np.array(standard_camera_rotato), degrees=False, extrinsic=True),
            )
            camera.set_local_pose(orientation=euler_angles_to_quat(np.array([camera_roll, camera_pitch, camera_yaw]), degrees=False, extrinsic=False),
                                  camera_axes="usd")
            camera.set_focal_length(4.0)
            camera.initialize()
            camera.add_distance_to_image_plane_to_frame()
            self._task_objects[camera.name] = camera

        # standard_camera_x = lookat_x + 4
        # standard_camera_y = lookat_y + 0
        # standard_camera_z = lookat_z + 2

        # standard_camera_detla_roll = math.atan2(standard_camera_y - lookat_y, 
        #                                         standard_camera_z - lookat_z
        #                                         )
        # standard_camera_detla_roll = -standard_camera_detla_roll

        # standard_camera_delta_pitch = math.atan2(standard_camera_x - lookat_x, 
        #                                          standard_camera_z - lookat_z
        #                                         )
        # standard_camera_delta_pitch = standard_camera_delta_pitch

        # standard_camera_delta_yaw = math.atan2(standard_camera_y - lookat_y, 
        #                                        standard_camera_x - lookat_x - 1.5,
        #                                        )
        # standard_camera_delta_yaw = np.deg2rad(90) + standard_camera_delta_yaw
        

        # standard_camera_rotato = [standard_camera_detla_roll, standard_camera_delta_pitch, standard_camera_delta_yaw]
        

        # standard_camera_prim_path = find_unique_string_name(
        #     initial_name="/World/standard_camera", is_unique_fn=lambda x: not is_prim_path_valid(x)
        # )
        # from scipy.spatial.transform import Rotation as R
        # standard_camera_name = find_unique_string_name(initial_name="standard_camera", is_unique_fn=lambda x: not self.scene.object_exists(x))
        # standard_camera = Camera(
        #     prim_path=standard_camera_prim_path,
        #     name=standard_camera_name,
        #     position=np.array([standard_camera_x, standard_camera_y, standard_camera_z]),
        #     frequency=20,
        #     resolution=(256, 256),
        #     # 不要在这里设置 orientation， 这里可能是用的 world 坐标系，需要用set_world_pose()来指定使用usd坐标系，才是我们一般认为的旋转（以相机为中心）
        #     # orientation=euler_angles_to_quat(np.array(standard_camera_rotato), degrees=False, extrinsic=True),
        # )
        # # print("standard_camera_get_world_pose()", standard_camera.get_world_pose(camera_axes="usd"))
        # # 这里 extrinsic 要设置为 False ,表示使用 xyz 固定角 进行旋转
        # standard_camera.set_local_pose(orientation=euler_angles_to_quat(np.array(standard_camera_rotato), degrees=False, extrinsic=False),
        #                                camera_axes="usd")
        # standard_camera.set_focal_length(4.0)
        # standard_camera.initialize()
        # standard_camera.add_distance_to_image_plane_to_frame()

        self._move_task_objects_to_their_frame()
        return


def build_task(my_world, num_of_tasks):
    tasks = []
    for i in range(num_of_tasks):
        tasks.append(FrankaPushButton(name="task" + str(i), offset=np.array([0, (i * 2) - 3, 0])))
        my_world.add_task(tasks[-1])
    my_world.reset()
    frankas = []
    botton_names = []
    bottons = []
    for i in range(num_of_tasks):
        task_params = tasks[i].get_params()
        frankas.append(my_world.scene.get_object(task_params["robot_name"]["value"]))
        botton_names.append(task_params["botton_name"]["value"])
        bottons.append(my_world.scene.get_object(task_params["botton_name"]["value"]))

    controllers = []
    for i in range(num_of_tasks):
        controllers.append(
            PushButtonController(name="push_button_controller", gripper=frankas[i].gripper, robot_articulation=frankas[i])
        )
        controllers[-1].reset()

    articulation_controllers = []
    for i in range(num_of_tasks):
        articulation_controllers.append(frankas[i].get_articulation_controller())
    return tasks, frankas, botton_names, bottons, controllers, articulation_controllers

if __name__ == "__main__":

    my_world = World(stage_units_in_meters=1.0)
    num_of_tasks = 2
    tasks, frankas, botton_names, bottons, controllers, articulation_controllers = build_task(my_world, num_of_tasks)
    my_world.pause()
    reset_needed = False
    while simulation_app.is_running():

        my_world.step(render=True)
        if my_world.is_stopped() and not reset_needed:
            # 清空my_world的所有内容
            my_world.clear()
            reset_needed = True
        if my_world.is_playing():
            if reset_needed:
                tasks, frankas, botton_names, bottons, controllers, articulation_controllers = build_task(my_world, num_of_tasks)
                reset_needed = False
            observations = my_world.get_observations()
            for i in range(num_of_tasks):
                articulation_controllers.append(frankas[i].get_articulation_controller())
                actions = controllers[i].forward(
                    picking_position=observations[botton_names[i]]["position"] + np.array([-0.2, 0, 0]),
                    # placing_position=observations[botton_names[i]]["target_position"],
                    placing_position=observations[botton_names[i]]["position"] + np.array([-0.08, 0, 0]),
                    current_joint_positions=observations[frankas[i].name]["joint_positions"],
                    end_effector_offset=np.array([0, 0, 0.01]),
                )
                articulation_controllers[i].apply_action(actions)

    simulation_app.close()
