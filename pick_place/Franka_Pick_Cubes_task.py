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
from pick_place_controller import PickPlaceController

# 假设这些函数存在于一个名为 rotations.py 的本地模块中
# from rotations import euler_angles_to_quat, euler_to_rot_matrix, rot_matrix_to_quat

class FrankaPickCubesSimulation:
    """
    一个用于封装Franka Emika机器人拾取立方体仿真的类。

    该类负责管理仿真世界的设置、对象的初始化、
    仿真循环的执行以及数据的收集。
    """

    def __init__(self, simulation_app, config):
        """
        初始化仿真应用。

        Args:
            simulation_app (SimulationApp): Isaac Sim的仿真应用实例。
            config (dict): 包含所有配置参数的字典。
        """
        self.simulation_app = simulation_app
        self.config = config
        self.my_world = None
        self.franka = None
        self.controller = None
        self.camera_list = []
        self.output_folder_list = []
        self.my_IK = None

    def setup_simulation(self):
        """配置初始的仿真环境。"""
        self.my_world = World(physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0, stage_units_in_meters=1.0)
        self.my_world.scene.add_default_ground_plane()
        self._setup_lighting()
        self._setup_franka()
        self._setup_fixed_cuboid()
        self.my_world.reset()

    def _setup_lighting(self):
        """设置场景的灯光。"""
        action_registry = omni.kit.actions.core.get_action_registry()
        light_action = action_registry.get_action("omni.kit.viewport.menubar.lighting", "set_lighting_mode_camera")
        light_action.execute()

    def _setup_franka(self):
        """配置Franka机器人及其控制器和IK求解器。"""
        self.franka = self.my_world.scene.add(
            Franka(prim_path="/World/Fancy_Franka", name="fancy_franka")
        )
        self.controller = PickPlaceController(
            name="pick_place_controller",
            gripper=self.franka.gripper,
            robot_articulation=self.franka,
        )
        # 初始化逆运动学求解器
        self.my_IK = KinematicsSolver(self.franka, end_effector_frame_name="right_gripper")


    def _setup_fixed_cuboid(self):
        """在场景中添加一个固定的立方体（台子）。"""
        self.my_world.scene.add(
            FixedCuboid(
                prim_path=self.config["fixed_cuboid"]["prim_path"],
                name=self.config["fixed_cuboid"]["name"],
                position=np.array(self.config["fixed_cuboid"]["position"]),
                scale=np.array(self.config["fixed_cuboid"]["scale"]),
                color=np.array(self.config["fixed_cuboid"]["color"]),
            )
        )

    def _generate_random_color(self):
        """从预定义的颜色列表中随机生成一个RGB颜色。"""
        colors_options = [
            [1, 0, 0], [0.9, 0.05, 0.05], [0.8, 0.1, 0.1],
            [0.05, 0.9, 0.05], [0, 1, 0], [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9], [0.1, 0.1, 0.8], [0, 0, 1]
        ]
        return random.choice(colors_options)

    def _create_dynamic_cube(self):
        """在一个随机位置创建并放置一个动态立方体。"""
        # 在一个扇形区域内随机生成立方体的位置
        while True:
            u = random.uniform(0, 1)
            v = random.uniform(0, 1)

            # 从配置中读取极坐标约束
            r_min = self.config["dynamic_cube"]["polar_constraints"]["r_min"]
            r_max = self.config["dynamic_cube"]["polar_constraints"]["r_max"]
            theta_start = self.config["dynamic_cube"]["polar_constraints"]["theta_start"]
            theta_end = self.config["dynamic_cube"]["polar_constraints"]["theta_end"]

            # 根据u确定半径，根据v确定角度
            r = r_min + u * (r_max - r_min)
            theta = theta_start + v * (theta_end - theta_start)

            # 将极坐标转换为笛卡尔坐标
            cuboid_position = [r * np.cos(theta), r * np.sin(theta)]
            target_position = self.config["task"]["target_position"]

            # 计算到原点和目标的距离
            distance_to_origin = math.sqrt(cuboid_position[0] ** 2 + cuboid_position[1] ** 2)
            distance_to_target = math.sqrt(
                (target_position[0] - cuboid_position[0]) ** 2 +
                (target_position[1] - cuboid_position[1]) ** 2
            )
            
            # 检查位置是否满足所有距离约束
            if (self.config["dynamic_cube"]["distance_range"]["min"] < distance_to_origin < self.config["dynamic_cube"]["distance_range"]["max"] and
                    distance_to_target > self.config["dynamic_cube"]["min_target_distance"]):
                break
        
        print(f"立方体到原点的距离: {distance_to_origin:.4f}")

        # 设置立方体的姿态和颜色
        cube_yaw = random.uniform(*self.config["dynamic_cube"]["yaw_range"])
        red, green, blue = self._generate_random_color()
        self.my_world.scene.add(
            DynamicCuboid(
                prim_path="/World/random_cube",
                name="fancy_cube",
                position=np.array([cuboid_position[0], cuboid_position[1], 0.1]), # 初始高度
                orientation=rot_utils.euler_angles_to_quats(np.array([0, 0, cube_yaw]), degrees=False),
                scale=np.array(self.config["dynamic_cube"]["scale"]),
                color=np.array([red, green, blue]),
            ))
        return cuboid_position

    def _remove_cameras(self):
        """移除场景中的相机。"""
        for camera in self.camera_list:
            self.my_world.scene.remove_object(name=camera.name)
        self.camera_list = []
    def _setup_cameras(self, series_index):
        """为数据采集配置和定位相机。"""
        
        self.output_folder_list = []

        # # 清理上一轮的相机
        # self._remove_cameras()

        # 创建新相机
        for i in range(self.config["cameras"]["num_cameras"]):
            # 创建输出文件夹
            output_folder = os.path.join(self.config["data_collection"]["output_path"], f"series_images_{series_index * self.config['cameras']['num_cameras'] + i}")
            os.makedirs(output_folder, exist_ok=True)
            self.output_folder_list.append(output_folder)

            # 随机化相机位置
            cam_config = self.config["cameras"]
            pos_range = cam_config["position_randomization"]
            camera_x = random.uniform(*pos_range["x"])
            camera_y = random.uniform(*pos_range["y"])
            camera_z = random.uniform(*pos_range["z"])
            
            # 计算相机朝向目标的姿态
            camera_delta_yaw = math.atan2(camera_y, camera_x)
            camera_delta_pitch = math.atan2(camera_z, math.sqrt((camera_x - 0.5) ** 2 + camera_y ** 2))
            camera_rotato = [0, camera_delta_pitch, math.pi + camera_delta_yaw]

            camera = Camera(
                prim_path=f"/World/camera_{i}",
                name=f"camera_{i}",
                position=np.array([camera_x, camera_y, camera_z]),
                frequency=cam_config["frequency"],
                resolution=tuple(cam_config["resolution"]),
                orientation=rot_utils.euler_angles_to_quats(np.array(camera_rotato), degrees=False),
            )
            camera.initialize()
            camera.add_distance_to_image_plane_to_frame()
            self.camera_list.append(camera)

            # 保存相机的外参矩阵 (RT)  $$$$$
            rotation_matrix = euler_to_rot_matrix(np.array(camera_rotato), degrees=False)
            translation_vector = np.array([camera_x, camera_y, camera_z])
            RT = np.eye(4)
            RT[:3, :3] = rotation_matrix
            RT[:3, 3] = translation_vector
            np.save(os.path.join(output_folder, "RT.npy"), RT)

    def _save_data(self, img_count, standard_camera):
        """保存图像、深度图和机器人状态数据。"""
        current_joint_positions = self.franka.get_joint_positions()
        ee_translation, ee_orientation_mat = self.my_IK.compute_end_effector_pose()

        

        for cam_index, camera in enumerate(self.camera_list):
            output_folder = self.output_folder_list[cam_index]
        
            # # 1. 从标准相机捕获并保存数据
            # standard_camera.get_current_frame()
            # standard_image = standard_camera.get_rgba()[:, :, :3]
            # standard_bgr_img = cv2.cvtColor(standard_image, cv2.COLOR_RGB2BGR)
            # standard_depth = standard_camera.get_depth().astype(np.float16)
            # cv2.imwrite(os.path.join(output_folder, f"standard_{img_count}.jpg"), standard_bgr_img)
            # np.save(os.path.join(output_folder, f"standard_{img_count}.npy"), standard_depth)
            # 2. 从当前场景相机捕获并保存数据
            camera.get_current_frame()
            image = camera.get_rgba()[:, :, :3]
            bgr_img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            depth = camera.get_depth().astype(np.float16)
            cv2.imwrite(os.path.join(output_folder, f"{img_count}.jpg"), bgr_img)
            np.save(os.path.join(output_folder, f"{img_count}.npy"), depth)
            
            # 3. 保存机器人状态数据
            franka_arm_para = {
                'EE_gripper': current_joint_positions[7:].tolist(), # 夹爪关节位置
                'EE_translation': ee_translation.tolist(), # 末端执行器位置
                'EE_rotation_quat': rot_matrix_to_quat(ee_orientation_mat).tolist(), # 末端执行器姿态（四元数）
            }
            with open(os.path.join(output_folder, f"{img_count}.json"), 'w') as f:
                json.dump(franka_arm_para, f, indent=4)

    def _setup_standard_camera(self):
        """配置一个具有固定视角的标准相机。"""
        cam_config = self.config["standard_camera"]
        pos = cam_config["position"]
        # 计算相机朝向场景中心的姿态
        delta_yaw = math.atan2(pos[1], pos[0])
        delta_pitch = math.atan2(pos[2], math.sqrt((pos[0] - 0.5) ** 2 + pos[1] ** 2))
        rotation = [0, delta_pitch, math.pi + delta_yaw]

        standard_camera = Camera(
            prim_path="/World/standard_camera",
            name="standard_camera",
            position=np.array(pos),
            frequency=cam_config["frequency"],
            resolution=tuple(cam_config["resolution"]),
            orientation=rot_utils.euler_angles_to_quats(np.array(rotation), degrees=False),
        )
        standard_camera.initialize()
        standard_camera.add_distance_to_image_plane_to_frame()
        return standard_camera

    def run_simulation(self):
        """运行主仿真循环。"""
        self.setup_simulation()

        # 创建一个用于全局视角的标准相机
        standard_camera = self._setup_standard_camera()

        while self.simulation_app.is_running():
            for t in range(self.config["simulation"]["num_series"]):
                print(f"--- 开始系列任务: {t} ---")
                
                # # 重置场景
                # self.my_world.reset()

                # 移除上一轮的相机
                self._remove_cameras()
                # 移除上一轮的立方体
                self.my_world.scene.remove_object(name="fancy_cube")

                # 重置场景
                self.my_world.reset()

                # 为每个系列任务设置相机和输出文件夹
                self._setup_cameras(t)

                # 创建一个新的动态立方体
                self._create_dynamic_cube()
                # # 重置场景
                # self.my_world.reset()
                _fancy_cube = self.my_world.scene.get_object("fancy_cube")

                # 重置控制器和机器人姿态
                self.controller.reset()
                self.franka.set_joint_positions(np.array(self.config["franka"]["initial_joint_positions"]))
                # self.my_world.step(render=True) # 确保姿态设置生效
                # time.sleep(2) # 等待机器人稳定

                img_count = 0
                step = 0
                while step < self.config["simulation"]["max_steps_per_series"]:
                    self.my_world.step(render=True)
                    if step < 20:
                        time.sleep(0.001)
                    step += 1

                    # 获取立方体当前位置和目标位置
                    cube_position, _ = _fancy_cube.get_world_pose()
                    target_pos_config = self.config["task"]["target_position"]
                    goal_position = np.array([target_pos_config[0], target_pos_config[1], self.config["task"]["placing_height"]])

                    # 使用PickPlaceController计算机器人动作
                    actions = self.controller.forward(
                        picking_position=cube_position,
                        placing_position=goal_position,
                        current_joint_positions=self.franka.get_joint_positions(),
                        end_effector_orientation=rot_utils.euler_angles_to_quats(
                            np.array([0, np.pi, 0]), degrees=False # 保持末端向下
                        ),
                    )
                    self.franka.apply_action(actions)

                    # 按设定的间隔保存数据
                    if step > 10 and step % self.config["data_collection"]["save_interval"] == 0:
                        img_count += 1
                        self._save_data(img_count, standard_camera)
                    
                    # 检查任务是否完成
                    pos_delta = np.max(np.abs(cube_position - goal_position))
                    if pos_delta < self.config["task"]["success_threshold"]:
                        print(f"系列 {t} 成功完成。")
                        break
                
                if pos_delta > self.config["task"]["success_threshold"]:
                    print(f"错误：系列 {t} 未能到达目标。最终位置偏差: {pos_delta:.4f}")

            break  # 完成所有系列后退出循环

from pick_place import PickPlace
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

class FrankaPickPlace(PickPlace):
    def __init__(
        self,
        name: str = "franka_pick_place",
        cube_initial_position: Optional[np.ndarray] = None,
        cube_initial_orientation: Optional[np.ndarray] = None,
        target_position: Optional[np.ndarray] = None,
        cube_size: Optional[np.ndarray] = None,
        offset: Optional[np.ndarray] = None,
        cameras_num: Optional[int] = 3,
    ) -> None:
        super().__init__(
            name=name,
            cube_initial_position=cube_initial_position,
            cube_initial_orientation=cube_initial_orientation,
            target_position=target_position,
            cube_size=cube_size,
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
        cube_prim_path = find_unique_string_name(
            initial_name="/World/Cube", is_unique_fn=lambda x: not is_prim_path_valid(x)
        )
        cube_name = find_unique_string_name(initial_name="cube", is_unique_fn=lambda x: not self.scene.object_exists(x))
        # self._cube = scene.add(
        #     DynamicCuboid(
        #         name=cube_name,
        #         position=self._cube_initial_position,
        #         orientation=self._cube_initial_orientation,
        #         prim_path=cube_prim_path,
        #         scale=self._cube_size,
        #         size=1.0,
        #         color=np.array([0, 0, 1]),
        #     )
        # )
        ###方法一，没办法读取经过物理变化之后的位置
        # prims.create_prim(
        #     prim_path=cube_prim_path,
        #     prim_type="Xform", # 创建一个Xform作为容器
        #     position=self._cube_initial_position,
        #     orientation=self._cube_initial_orientation,
        #     # scale=[0.7, 0.6 , 0.9],
        #     usd_path="./cube_SLDASM_red.usd" # 通过 usd_path 参数引用外部USD文件
        # )
        
        # # 返回一个指向已创建prim的XFormPrim对象，
        # # 以便场景可以识别和管理它。
        # self._cube = XFormPrim(
        #             prim_path=cube_prim_path,
        #             name=cube_name
        #         )

        # scene.add(self._cube)

        ## 方法2, AttributeError: 'NoneType' object has no attribute 'is_homogeneous'
        # add_reference_to_stage(usd_path="./button.usd" , prim_path=cube_prim_path)
        # self._cube = Articulation(
        #                         prim_path=cube_prim_path,
        #                         name= cube_name,
        #                         position=self._cube_initial_position,
        #                         orientation = self._cube_initial_orientation,
        #                         # scale = np.array(size)
        #                         )
        # scene.add(self._cube)

        ## 方法3
        # add_reference_to_stage(usd_path="./button.usd" , prim_path=cube_prim_path)
        # self._cube = SingleRigidPrim(
        #     prim_path=cube_prim_path, 
        #     name=cube_name,
        #     position=self._cube_initial_position,
        #     orientation = self._cube_initial_orientation,
        #     )
        # scene.add(self._cube)


        add_reference_to_stage(usd_path="./button.usd" , prim_path=cube_prim_path)
        self._cube = scene.add(
            XFormPrim(
                prim_path=cube_prim_path,
                name=cube_name,
                position=self._cube_initial_position,
                orientation=self._cube_initial_orientation,
                scale = np.array([0.4,0.6,1.02])
            )
        )

        self._task_objects[self._cube.name] = self._cube
        self._robot = self.set_robot()
        scene.add(self._robot)
        self._task_objects[self._robot.name] = self._robot
        self._task_objects[self._cube.name] = self._cube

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
        tasks.append(FrankaPickPlace(name="task" + str(i), offset=np.array([0, (i * 2) - 3, 0])))
        my_world.add_task(tasks[-1])
    my_world.reset()
    frankas = []
    cube_names = []
    cubes = []
    for i in range(num_of_tasks):
        task_params = tasks[i].get_params()
        frankas.append(my_world.scene.get_object(task_params["robot_name"]["value"]))
        cube_names.append(task_params["cube_name"]["value"])
        cubes.append(my_world.scene.get_object(task_params["cube_name"]["value"]))

    controllers = []
    for i in range(num_of_tasks):
        controllers.append(
            PickPlaceController(name="pick_place_controller", gripper=frankas[i].gripper, robot_articulation=frankas[i])
        )
        controllers[-1].reset()

    articulation_controllers = []
    for i in range(num_of_tasks):
        articulation_controllers.append(frankas[i].get_articulation_controller())
    return tasks, frankas, cube_names, cubes, controllers, articulation_controllers

if __name__ == "__main__":

    my_world = World(stage_units_in_meters=1.0)
    num_of_tasks = 2
    tasks, frankas, cube_names, cubes, controllers, articulation_controllers = build_task(my_world, num_of_tasks)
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
                tasks, frankas, cube_names, cubes, controllers, articulation_controllers = build_task(my_world, num_of_tasks)
                reset_needed = False
            observations = my_world.get_observations()
            for i in range(num_of_tasks):
                articulation_controllers.append(frankas[i].get_articulation_controller())
                actions = controllers[i].forward(
                    picking_position=observations[cube_names[i]]["position"],
                    placing_position=observations[cube_names[i]]["target_position"],
                    current_joint_positions=observations[frankas[i].name]["joint_positions"],
                    end_effector_offset=np.array([0, 0, 0]),
                )
                articulation_controllers[i].apply_action(actions)

    simulation_app.close()
