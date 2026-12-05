#!/bin/bash
# ============================================================================
# 边跑边把最新运行日志推到 GitHub（独立 worktree + 独立分支）
#
# 用法（在仓库根目录）：
#   nohup bash src/robot_slam/scripts/live_log_push.sh 60 \
#         >/tmp/live_log_push.out 2>&1 &
#   tail -f /tmp/live_log_push.out          # 看推送状态
#   kill "$(cat /tmp/live_log_push.pid)"    # 停止
#
# 参数：
#   $1 间隔秒（默认 60，最小 15；越小仓库涨得越快）
#   $2 分支名前缀（默认 logs/live -> logs/live-20261205）
#
# 为什么这么做：
#   * logs/ 被 .gitignore 忽略，必须 git add -f，否则一条都进不去；
#   * 用独立 worktree，不切换当前分支，不会打断正在跑的导航；
#   * 每轮只 commit 有变化的内容；push 失败不退出，下一轮自动重试，
#     所以现场断网跑完再联网也能补齐；
#   * 记录的是"当前文件全量快照"，每轮一个提交，仓库体积按运行时长增长。
#     跑完建议删分支收尾：
#       git push origin --delete logs/live-20261205
#       git worktree remove --force /tmp/117843-live-logs
# ============================================================================
set -u

INTERVAL=${1:-60}
PREFIX=${2:-logs/live}
if [ "$INTERVAL" -lt 15 ] 2>/dev/null; then
  INTERVAL=15
fi

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
BRANCH="$PREFIX-$(date +%Y%m%d)"
WT="${LIVE_LOG_WORKTREE:-/tmp/117843-live-logs}"
PIDFILE=/tmp/live_log_push.pid
AUTHOR_NAME="${GIT_AUTHOR_NAME:-live-log}"
AUTHOR_EMAIL="${GIT_AUTHOR_EMAIL:-live-log@localhost}"

cd "$REPO" || exit 1
echo "仓库   $REPO"
echo "分支   $BRANCH"
echo "worktree $WT"
echo "间隔   ${INTERVAL}s"

# 复用已有 worktree；否则新建（远端已有同名分支就从远端接续）
if [ ! -e "$WT/.git" ]; then
  rm -rf "$WT"
  if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
    git fetch -q origin "$BRANCH" &&
      git worktree add -B "$BRANCH" "$WT" FETCH_HEAD >/dev/null 2>&1
  else
    git worktree add -b "$BRANCH" "$WT" >/dev/null 2>&1
  fi
  if [ ! -e "$WT/.git" ]; then
    echo "worktree 创建失败：$WT" >&2
    exit 1
  fi
fi

echo $$ > "$PIDFILE"
trap 'echo "收到停止信号，退出"; rm -f "$PIDFILE"; exit 0' INT TERM

while true; do
  mkdir -p "$WT/logs"
  shopt -s nullglob
  files=("$REPO"/logs/run_*.log*)
  shopt -u nullglob

  if [ ${#files[@]} -eq 0 ]; then
    echo "$(date '+%F %T') 还没有日志文件（logs/run_*.log），等待"
  else
    cp -f "${files[@]}" "$WT/logs/" 2>/dev/null
    git -C "$WT" add -f logs >/dev/null 2>&1
    if git -C "$WT" diff --cached --quiet; then
      echo "$(date '+%F %T') 日志无变化，跳过提交"
    else
      git -C "$WT" -c user.name="$AUTHOR_NAME" -c user.email="$AUTHOR_EMAIL" \
          commit -q -m "live log $(date '+%F %T')（${#files[@]} 个文件）" \
          >/dev/null 2>&1 && echo "$(date '+%F %T') 本地提交完成"
    fi
    if timeout 60 git -C "$WT" push -q origin "$BRANCH" >/dev/null 2>&1; then
      echo "$(date '+%F %T') 推送成功 -> origin/$BRANCH"
    else
      echo "$(date '+%F %T') 推送失败（本地提交保留，下一轮重试）"
    fi
  fi
  sleep "$INTERVAL"
done
