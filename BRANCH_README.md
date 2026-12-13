# 分支一：`feat/web-telemetry-workbench`（方案 A：Web 多面板 SLAM 工程工作台）

对应 RDK X5 小车独立工作空间：**`~/ws_exhibition_web`**

## 架构特点
- **极低内存占用**：不开启重型 OpenGL RViz2，采用纯标准库 Python WebSocket 桥接 + Firefox `--kiosk` 全屏 HTML5 Canvas 渲染，适合 RDK X5（3GiB RAM）长时间展会运行。
- **同屏硬核信息**：
  1. **左主区**：Cartographer 2D 栅格建图 `/map` + YDLIDAR T-mini Pro 实时点云 + 3D 拉伸点云视角 + 历史轨迹 + TF2 坐标系。
  2. **右上区**：Angstrong HP60C 深度相机实时 **伪彩色测距热力图（带中心点米级测距准星）** / **RGB + ORB 特征角点** / **RGB+深度双拼视图**。
  3. **右下区**：实车 **`/cmd_vel` vs `/vel_raw` PID 速度闭环双曲线示波器** + **9 轴 IMU 角速度波形** + **实测电池电压 `/voltage`** + 实时话题频率。
- **手柄键位（适配车上 DragonRise 手柄）**：
  - `Btn 9`：切换控车解锁 / 锁定（也可在启动时传 `REQUIRE_DEADMAN=true` 改为按住 R1 才允许动）
  - 左摇杆：麦轮全向平移（前后 + 横移）；右摇杆：旋转；十字键：控制 2 自由度云台
  - `L1 (Btn 6)` / `L3 (Btn 13)`：切换 3 档建图安全限速（`0.22 / 0.38 / 0.58 m/s`）+ 车底 RGB 灯效反馈
  - `A / B`：切换 2D SLAM / 3D 点云视图；`X`：清空点云残影；`Y`：切换 HP60C 深度热力图 / ORB 特征 / 双拼模式

## 在 RDK X5 上一键启动
```bash
cd ~/ws_exhibition_web
chmod +x start_web_exhibition.sh
./start_web_exhibition.sh
```
*(若想从电脑浏览器远程查看，访问 `http://192.168.10.89:8088` 即可。)*
