#!/bin/sh
# 板上重启后端 + 触摸屏（放 /home/HwHiAiUser/microscope_app/restart_ui.sh）
# 注意：不能用 pkill -f "app.py" —— 它会匹配到这条命令自己的 shell 然后自杀。
cd /home/HwHiAiUser/microscope_app || exit 1
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64:$LD_LIBRARY_PATH
export DISPLAY=:0
export XAUTHORITY=/home/HwHiAiUser/.Xauthority

for p in $(pgrep -f "python3 touch_ui[.]py"); do kill "$p"; done
for p in $(pgrep -f "python3 app[.]py"); do kill "$p"; done
sleep 2

nohup /usr/local/miniconda3/bin/python3 app.py --camera 0 --out out > webapp.log 2>&1 < /dev/null &
i=0
while [ $i -lt 30 ]; do
    sleep 1
    if curl -s --max-time 2 http://127.0.0.1:8080/api/status > /dev/null 2>&1; then break; fi
    i=$((i + 1))
done
echo "backend ready after ${i}s"

nohup /usr/local/miniconda3/bin/python3 touch_ui.py > touch_ui.log 2>&1 < /dev/null &
sleep 6
echo "--- pids ---"
pgrep -af "python3 touch_ui[.]py"
pgrep -af "python3 app[.]py"
echo "--- touch_ui.log tail ---"
tail -5 touch_ui.log
