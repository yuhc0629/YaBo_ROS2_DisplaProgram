# YaBo_ROS2_DisplaProgram

面向**高中生展会技术实力展示**的 **亚博 Rosmaster M1（麦克纳姆轮全向车）+ 地瓜派 RDK X5** 双路线 ROS2 Humble 演示工程。  
本仓库包含**两条完全独立的技术分支**，对应 RDK X5 上两个互不干扰的独立工作空间，均**不修改出厂 `~/yahboomcar_ros2_ws` 与开机自启**，方便现场对比选型。

---

## 实车硬件基线（已实测）

- **主控**：D-Robotics RDK X5 V1.0（Ubuntu 22.04.5 LTS / ROS2 Humble / 3.0 GiB 可用内存）
- **底盘**：Yahboom Rosmaster M1 麦轮全向车（`Mcnamu_driver_M1`，`/dev/myserial`）
  - 话题：`/cmd_vel`（全向 `vx/vy/wz`）、`/vel_raw`、`/imu/data_raw`、`/imu/mag`、`/voltage`、`/Buzzer`、`/RGBLight`、`/Servo`
- **激光雷达**：YDLIDAR T-mini Pro（`/dev/rplidar`，10Hz，12m，带反射强度）
- **3D 深度相机**：Angstrong HP60C RGB-D（`ascamera`，`640×480` RGB + 深度图 + 3D 彩色点云）
- **交互外设**：DragonRise USB 手柄（`/dev/input/js0`）+ 10 寸 HDMI 显示屏（`1920×1200` / `1920×1080`）

---

## 双技术分支对比

| 维度 | 分支一：`feat/web-telemetry-workbench` | 分支二：`feat/native-rviz-rgbd-slam` |
| :--- | :--- | :--- |
| **小车工作空间** | `~/ws_exhibition_web` | `~/ws_exhibition_rviz` |
| **展示形态** | Firefox `--kiosk` 全屏 Web 工程工作台（Foxglove/实验室风格） | 纯原生 ROS2 **RViz2** 全屏深色极客模式 |
| **核心画面** | 2D/3D 激光 SLAM + HP60C 实时深度热力图/ORB特征 + PID 速度闭环波形 + 9轴 IMU 波形 + 电池电压 | M1 3D 麦轮 URDF 模型 + TF2 坐标树 + Cartographer 实时 `/map` + **HP60C 真 3D 彩色点云** + 3D 悬浮遥测 Marker |
| **资源占用** | 极低（非常适合 RDK X5 3GiB 长时间稳态展出） | 中高（已内置 NumPy 降采样节流节点保障流畅） |
| **一键启动脚本** | `~/ws_exhibition_web/start_web_exhibition.sh` | `~/ws_exhibition_rviz/start_rviz_exhibition.sh` |
| **教学讲解侧重** | 自动控制 PID 闭环、传感器融合、深度测距、SLAM 建图 | ROS2 空间几何 TF2、URDF 建模、真 3D RGB-D 点云融合、激光 SLAM |

---

## 快速切换查看分支

```bash
git checkout feat/web-telemetry-workbench   # 方案 A：Web 多面板工程工作台
git checkout feat/native-rviz-rgbd-slam     # 方案 B：原生 RViz2 真 3D RGB-D 点云 + SLAM
```
