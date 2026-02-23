#!/bin/bash
INSTANCE_ID=$1
BIND_REQUEST_ID=$2
cd datafusion-ballista
echo "Current working directory: $(pwd)"

# 杀死 executor_start.sh
echo "Killing executor_start.sh..."
ps -ef | grep executor_start.sh | grep -v grep | awk '{print $2}' | xargs -r kill -9

# 杀死 ballista-executor
echo "Killing ballista-executor..."
ps -ef | grep ballista-executor | grep -v grep | awk '{print $2}' | xargs -r kill -9

. ./env_export.sh

# 检查环境变量是否设置
if [ -z "$SERVERLESS_BALLISTA_DIR" ]; then
    echo "错误: SERVERLESS_BALLISTA_DIR 环境变量未设置"
    exit 1
fi

CURRENT_REQUEST_PREFIX=${BIND_REQUEST_ID%%:*}
LOG_FILES=$(find "$SERVERLESS_BALLISTA_DIR" -name "executor_${INSTANCE_ID}_*.log")

# 检查每个日志文件，删除那些 BIND_REQUEST_ID 前缀不匹配的文件
for LOG_FILE in $LOG_FILES; do
    # 从文件名中提取 BIND_REQUEST_ID 部分
    FILE_NAME=$(basename "$LOG_FILE")
    REQUEST_ID_PART=${FILE_NAME#executor_${INSTANCE_ID}_}
    REQUEST_ID_PART=${REQUEST_ID_PART%.log}
    
    # 提取 REQUEST_ID 的前缀部分（冒号前）
    FILE_REQUEST_PREFIX=${REQUEST_ID_PART%%:*}
    
    # 如果前缀不同，则删除文件
    if [ "$FILE_REQUEST_PREFIX" != "$CURRENT_REQUEST_PREFIX" ]; then
        echo "删除不匹配的日志文件: $LOG_FILE (前缀 $FILE_REQUEST_PREFIX 与当前前缀 $CURRENT_REQUEST_PREFIX 不同)"
        rm -f "$LOG_FILE"
    else
        echo "保留匹配的日志文件: $LOG_FILE"
    fi
done

echo "Done."
