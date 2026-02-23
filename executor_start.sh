cd datafusion-ballista
echo "Current working directory: $(pwd)"

SCHEDULER_HOST_=$1
VM_SPEC_ID=$2
INSTANCE_ID=$3
BIND_RR_ID=$4
EXECUTOR_MODE_=$5

echo "Starting executor with Scheduler Host: $SCHEDULER_HOST_, instance ID: $INSTANCE_ID, VM spec ID: $VM_SPEC_ID, Bind RR ID: $BIND_RR_ID, EXECUTOR_MODE: $EXECUTOR_MODE_"

. ./env_export.sh

# 检查环境变量是否设置
if [ -z "$SERVERLESS_BALLISTA_DIR" ]; then
    echo "错误: SERVERLESS_BALLISTA_DIR 环境变量未设置"
    exit 1
fi

RUST_LOG=info $SERVERLESS_BALLISTA_DIR/target/$EXECUTOR_MODE_/ballista-executor --bind-port 50061 --bind-grpc-port 50062 --task-scheduling-policy push-staged --executor-name executor_$INSTANCE_ID_$BIND_RR_ID --vm-spec-id $VM_SPEC_ID --ecs-instance-id $INSTANCE_ID --scheduler-host $SCHEDULER_HOST_