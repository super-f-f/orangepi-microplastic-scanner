#!/bin/bash
# ============================================================
# board_export_usb.sh — 不联网也能把结果带走（U 盘兜底方案）
# ============================================================
# 用法：
#   sudo bash board_export_usb.sh              # 自动找 U 盘，拷进去
#   sudo bash board_export_usb.sh /path/to/dir # 拷到指定目录
#
# 原理：不在板端另写一套打包逻辑，而是用 curl 调本机 Web 的 /api/export，
#      所以 U 盘里拿到的 zip 和网页上点【导出结果】下载的完全一致
#      （同一份代码、同一个 README、同一个拼接逻辑）。
#
# 前提：app.py 正在跑（127.0.0.1:8080）。没跑就先启动：
#   cd ~/microscope_app && /usr/local/miniconda3/bin/python3 app.py
# ============================================================

set -u

PORT=8080
STAMP="$(date +%Y%m%d_%H%M)"
ZIP="/tmp/microparticle_${STAMP}.zip"

c_ok()   { printf '\033[32m%s\033[0m\n' "$*"; }
c_warn() { printf '\033[33m%s\033[0m\n' "$*"; }
c_err()  { printf '\033[31m%s\033[0m\n' "$*"; }

DEST="${1:-}"

find_usb() {
  # 常见挂载根：Debian/Ubuntu 系 /media/<user>/<label>、新版 /run/media/<user>/<label>
  local cand
  for root in /media /run/media; do
    [ -d "$root" ] || continue
    cand="$(find "$root" -maxdepth 2 -mindepth 2 -type d 2>/dev/null | head -1)"
    if [ -n "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

echo "=== 1/3 检查 Web 服务 ==="
if ! curl -s -m 5 -o /dev/null "http://127.0.0.1:${PORT}/api/status"; then
  c_err "本机 ${PORT} 端口没响应，app.py 没在跑。先启动再执行本脚本。"
  exit 1
fi
c_ok "服务在线"

echo ""
echo "=== 2/3 生成结果包（会顺手重拼一次全景图）==="
if ! curl -s -m 300 -o "$ZIP" "http://127.0.0.1:${PORT}/api/export?what=result"; then
  c_err "导出请求失败"
  exit 1
fi
if [ ! -s "$ZIP" ]; then
  c_err "导出文件为空，看 app.py 日志"
  exit 1
fi
SZ=$(du -h "$ZIP" | cut -f1)
c_ok "已生成 $ZIP ($SZ)"

echo ""
echo "=== 3/3 拷到 U 盘 ==="
if [ -z "$DEST" ]; then
  if ! DEST="$(find_usb)"; then
    c_err "没找到 U 盘挂载点。请插上 U 盘后重试，或手动指定：sudo bash board_export_usb.sh /mnt/usb"
    echo "（已生成的包还在 $ZIP，插好 U 盘后 cp 过去也行）"
    exit 1
  fi
fi
if [ ! -d "$DEST" ]; then
  c_err "目标目录不存在：$DEST"
  exit 1
fi
if cp "$ZIP" "$DEST/"; then
  sync
  c_ok "已拷到 $DEST/$(basename "$ZIP")"
  echo ""
  echo "把这个 zip 拿到电脑上解压，用 MicroplasticDetector 打开里面的 panorama.jpg。"
else
  c_err "拷贝失败（U 盘是只读/空间不足？）"
  exit 1
fi
