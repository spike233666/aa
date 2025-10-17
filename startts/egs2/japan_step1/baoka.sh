#!/bin/bash
export PYTHONPATH=/speechfs02/users/liyunpei/startts:${PYTHONPATH}
echo "开始持续运行infer.py..."

while true; do
    echo "$(date): 启动infer.py"
    python3 infer.py
    echo "$(date): infer.py退出，2秒后重启..."
    sleep 2
done