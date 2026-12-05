#!/bin/bash
# ============================================================================
# 一键启动（统一工作空间 ~/117843）
#
# 用法：
#   ./117843.sh            已知地图导航 + 完整巡检任务（默认，推荐）
#   ./117843.sh template1 x,y heading   模板 1 东向路线，传入实测格网原点与朝向（度）
#   ./117843.sh map        仅建图（gmapping），不启动 amcl / move_base
#   ./117843.sh check      定位自检：起底盘/导航/RViz，并跑激光-地图贴合度检查
#   ./117843.sh help       显示本帮助
#
# 重要：建图与定位都会发布 map -> odom，两者互斥，不要同时运行。
#       建图完成后用 `roslaunch robot_slam save_map.launch` 保存地图。
# ============================================================================
set -u

WORKSPACE="${WORKSPACE:-$HOME/117843}"
MODE="${1:-nav}"
TAB_COUNT=0

case "$MODE" in
  nav|map|check) ;;
  template1)
    number='[-+]?([0-9]+([.][0-9]*)?|[.][0-9]+)'
    if [[ $# -ne 3 || ! ${2:-} =~ ^${number},${number}$ || ! ${3:-} =~ ^${number}$ ]]; then
      echo "用法: $0 template1 x,y heading（1 号格中心的 map 坐标，1→10 的 map 朝向，单位为度）" >&2
      exit 2
    fi
    ;;
  help|-h|--help)
    # 按注释块自适应（原来写死 2,17p，新增一行用法后会把 set -u / WORKSPACE 也打出来）
    awk 'NR > 1 && /^set -u$/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"
    exit 0
    ;;
  *)
    echo "未知模式: $MODE（可选: nav / template1 / map / check）" >&2
    exit 2
    ;;
esac

if [ ! -f "$WORKSPACE/devel/setup.bash" ]; then
  echo "未找到 $WORKSPACE/devel/setup.bash，请先 catkin_make" >&2
  exit 1
fi

SRC="source $WORKSPACE/devel/setup.bash"

# ---------- 加载本机凭据（config/local.env 不入库） ----------
if [ -f "$WORKSPACE/config/local.env" ]; then
  # shellcheck disable=SC1090
  . "$WORKSPACE/config/local.env"
  echo "已加载凭据: $WORKSPACE/config/local.env"
fi

# ---------- 导航参数：地图与 AMCL 初始位姿 ----------
# MAP_NAME      : 默认 my_map.yaml（与 LZR_run.py 的目标点坐标配套）
# INITIAL_POSE  : "x y yaw(度)"，例如 "1.58 0.35 -90"，弧度换算由本脚本完成
NAV_ARGS="map_name:=${MAP_NAME:-my_map.yaml}"
echo "地图: ${MAP_NAME:-my_map.yaml}"
if [ -n "${INITIAL_POSE:-}" ]; then
  read -r POSE_X POSE_Y POSE_YAW <<< "$INITIAL_POSE"
  if [ -n "${POSE_X:-}" ] && [ -n "${POSE_Y:-}" ] && [ -n "${POSE_YAW:-}" ]; then
    POSE_A_RAD=$(awk -v d="$POSE_YAW" 'BEGIN{printf "%.6f", d*3.141592653589793/180}')
    NAV_ARGS="$NAV_ARGS initial_pose_x:=$POSE_X initial_pose_y:=$POSE_Y initial_pose_a:=$POSE_A_RAD"
    echo "初始位姿: x=$POSE_X m, y=$POSE_Y m, yaw=$POSE_YAW° (${POSE_A_RAD} rad)"
  else
    echo "[警告] INITIAL_POSE 格式应为 \"x y yaw(度)\"，当前值: $INITIAL_POSE"
  fi
else
  echo "[提示] 未设置 INITIAL_POSE，AMCL 将从地图原点那一角起步；"
  echo "       在 config/local.env 里加 INITIAL_POSE=\"x y yaw(度)\" 即可免去每次手点 2D Pose Estimate"
fi

# ---------- 启动前自检（只告警，不阻塞） ----------
for dev in /dev/abot /dev/rplidar /dev/video0; do
  [ -e "$dev" ] || echo "[警告] 设备不存在: $dev（底盘/雷达/相机会启动失败）"
done
if [ -z "${VOLC_TTS_APPID:-}" ] || [ -z "${VOLC_TTS_TOKEN:-}" ]; then
  echo "[警告] 未设置 VOLC_TTS_APPID / VOLC_TTS_TOKEN，语音播报会失败"
fi
if [ -z "${VOLC_ARK_API_KEY:-}" ]; then
  echo "[警告] 未设置 VOLC_ARK_API_KEY，视觉识别会失败"
fi

# ---------- 清理上次残留节点 ----------
rosnode kill -a >/dev/null 2>&1
sleep 0.5

start_tab() {
  local title="$1"
  local cmd="$2"
  if [ "$TAB_COUNT" -eq 0 ]; then
    gnome-terminal --window --title="$title" -- bash -c "$cmd; exec bash" &
  else
    gnome-terminal --tab --title="$title" -- bash -c "$cmd; exec bash" &
  fi
  TAB_COUNT=$((TAB_COUNT + 1))
  sleep 0.3
}

start_tab "roscore" "roscore"

if [ "$MODE" = "map" ]; then
  # ---------------- 建图模式 ----------------
  start_tab "base"      "sleep 2; $SRC; roslaunch abot_bringup robot_with_imu.launch"
  start_tab "gmapping"  "sleep 5; $SRC; roslaunch robot_slam gmapping.launch"
  start_tab "rviz"      "sleep 6; $SRC; roslaunch robot_slam view_mapping.launch"
  echo "建图模式已启动。建图完成后执行："
  echo "  $SRC; roslaunch robot_slam save_map.launch"
  exit 0
fi

if [ "$MODE" = "check" ]; then
  # ---------------- 定位自检模式 ----------------
  # 只起底盘、已知地图导航与 RViz，不启动任务主控/语音，避免自检时车动起来。
  start_tab "base"       "sleep 2; $SRC; roslaunch abot_bringup robot_with_imu.launch"
  start_tab "navigation" "sleep 5; $SRC; roslaunch robot_slam navigation.launch $NAV_ARGS"
  start_tab "rviz"       "sleep 7; $SRC; roslaunch robot_slam view_nav.launch"
  start_tab "nav-log"    "sleep 9; $SRC; python3 $WORKSPACE/src/robot_slam/scripts/nav_log_filter.py"
  start_tab "selfcheck"  "sleep 12; $SRC; python3 $WORKSPACE/src/robot_slam/scripts/check_localization.py; echo; python3 $WORKSPACE/src/robot_slam/scripts/check_map_alignment.py; echo; python3 $WORKSPACE/src/robot_slam/scripts/check_costmap_obstacle.py"
  echo "自检模式（不启动任务主控与语音，车不会动）："
  echo "  1) check_localization.py  确认 AMCL 在跑、/initialpose 能被接收、map->odom 未冲突"
  echo "  2) check_map_alignment.py 统计激光与地图墙线的贴合度"
  echo "  3) nav-log 标签页         看目标耗时、恢复行为(rotate_recovery)、停滞提示"
  echo "  4) odom_check.py          手动走 1m/转 90°，比 /wheel_odom 与实测"
  echo "  5) goal_accuracy.py       量出实车位置，分解 到点=定位误差+控制误差"
  echo "  6) check_dwa_params.py    核对生效转向参数（静止纯旋转可采样判据）"
  echo "  7) check_costmap_obstacle.py 核对挡板是否进局部代价地图、有无漏标扇区，"
  echo "                               并算沿车头方向再前进多少就压到致命格"
  echo ""
  echo "在 RViz 用 2D Pose Estimate 设好位姿后，可单独复跑："
  echo "  $SRC"
  echo "  python3 $WORKSPACE/src/robot_slam/scripts/check_localization.py --pose \"x y yaw\" --nomotion"
  echo "  python3 $WORKSPACE/src/robot_slam/scripts/check_map_alignment.py"
  exit 0
fi

# ---------------- 导航 + 任务模式 ----------------
start_tab "base"      "sleep 2; $SRC; roslaunch abot_bringup robot_with_imu.launch"
start_tab "rviz"      "sleep 4; $SRC; roslaunch robot_slam view_nav.launch"
start_tab "usb_cam"   "sleep 5; $SRC; roslaunch track_tag usb_cam_with_calibration.launch"
start_tab "ar_tag"    "sleep 6; $SRC; roslaunch track_tag ar_track_camera.launch"
start_tab "vlm"       "sleep 7; cd $WORKSPACE/src/abot_vlm/scripts && python3 identify_service.py"
# navigation 必须在相机/驱动之后启动，AMCL 需要 scan 与 TF 同时就绪
start_tab "navigation" "sleep 9; $SRC; roslaunch robot_slam navigation.launch $NAV_ARGS"
start_tab "nav-log"   "sleep 10; $SRC; python3 $WORKSPACE/src/robot_slam/scripts/nav_log_filter.py"
start_tab "tts"       "sleep 11; $SRC; python3 $WORKSPACE/src/TTS_audio/scripts/TTS.py"
# 任务主控要等 /fruit_detection 与 /tts_service 起来
# 附加参数可用 config/local.env 的 MISSION_ARGS 传，例如：
#   export MISSION_ARGS="_enable_transit:=false"   强制关掉中转点绕行（一般不需要，
#                                                  程序已按底图判据格+直连走廊自动判断）
#   export MISSION_ARGS="_goal_timeout:=50.0"      单段导航加时（提速后 max_vel_x
#                                                  0.15，实测轮速约 0.10~0.12m/s，
#                                                  2.16m 直段约 20~22s；纯零速度时加时无效）
#   export MISSION_ARGS="_start_kick:=0"           起步段默认已关闭（源码默认 0）；
#                                                  写 0.6 才恢复"先直行一小段"
MISSION_ARGS="${MISSION_ARGS:-}"
if [ "$MODE" = "template1" ]; then
  MISSION_ARGS="$MISSION_ARGS _template1_east_route:=true _grid_origin:=$2 _grid_heading:=$3"
  MISSION_BANNER="echo '=== mission 日志窗口（模板1 东向路线）==='; echo '  唤醒前必须看到: [Grid] 已按…换算 / 模板1东向路线=启用'; echo '  第一检测点后看: [模板1] 到 15 号格 … 有全局路径'; echo \"  文件日志: $WORKSPACE/logs/run_*.log\""
  echo "模板 1 东向路线: $WORKSPACE/LZR_run.py，格网原点=$2，朝向=$3°"
  echo "任务日志看 mission 标签页；文件日志 $WORKSPACE/logs/run_*.log"
else
  MISSION_BANNER="echo '=== mission 日志窗口（普通模式 nav）==='; echo '  本轮不会走 14 -> 15 东向路线（_template1_east_route 未开）'; echo '  要跑模板1: ./117843.sh template1 x,y heading'; echo \"  文件日志: $WORKSPACE/logs/run_*.log\""
  echo "普通导航模式（不含模板1 东向路线）；任务日志看 mission 标签页"
fi
start_tab "mission"   "sleep 12; $SRC; $MISSION_BANNER; python3 $WORKSPACE/LZR_run.py $MISSION_ARGS; echo ''; echo '=== LZR_run.py 已退出，完整日志见 $WORKSPACE/logs/ ==='"
start_tab "wakeup"    "sleep 13; $SRC; cd $WORKSPACE/src/robot_slam/scripts && python3 start.py"
