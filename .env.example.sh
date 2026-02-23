#!/usr/bin/env bash
# Environment variables template (DO NOT commit real secrets)

set -euo pipefail

############################
# User info (optional)
############################
export USER_NAME="your_username"
# Avoid storing plaintext passwords in files. Prefer SSH keys / secret managers.
export USER_PASSWORD=""

############################
# Alibaba Cloud credentials
############################
export ALIBABA_CLOUD_ACCESS_KEY_ID="YOUR_ACCESS_KEY_ID"
export ALIBABA_CLOUD_ACCESS_KEY_SECRET="YOUR_ACCESS_KEY_SECRET"
# Region ID (see: https://api.aliyun.com/product/Ecs)
export REGION_ID="cn-hongkong"

############################
# Scheduler instance info
############################
# Scheduler ECS private IP is sufficient
export SCHEDULER_HOST="172.19.xxx.xxx"
export SCHEDULER_PORT="50050"
export SCHEDULER_INSTANCE_ID="i-xxxxxxxxxxxxxxxxxxxx"

############################
# OSS access (S3-compatible)
############################
export AWS_ACCESS_KEY_ID="${ALIBABA_CLOUD_ACCESS_KEY_ID}"
export AWS_SECRET_ACCESS_KEY="${ALIBABA_CLOUD_ACCESS_KEY_SECRET}"
export AWS_REGION="${REGION_ID}"
export AWS_ENDPOINT_URL="https://<bucket>.oss-cn-hongkong-internal.aliyuncs.com"
export AWS_VIRTUAL_HOSTED_STYLE_REQUEST=true

############################
# Project directories
############################
export SERVERLESS_BALLISTA_DIR="/home/<user>/datafusion-ballista"
export DATAFUSION_DEPENDENCY_DIR="/home/<user>/BallistaDF"
export BRAIN_SERVER_DIR="${SERVERLESS_BALLISTA_DIR}/brain_server"
export BRAIN_SERVER_ON="on"
export DATASET_DIR="${BRAIN_SERVER_DIR}/src/predict_model/train_datasets"
export MODEL_DIR="${BRAIN_SERVER_DIR}/src/predict_model/models"

############################
# ECS provisioning config (used on scheduler side)
############################
# IMAGE_ID is expected to be used only on the Scheduler ECS instance.
# Executors may run on older images; they do not rely on IMAGE_ID, so this does not create a loop.
export IMAGE_ID="m-xxxxxxxxxxxxxxxxxxxx"
export SECURITY_GROUP_ID="sg-xxxxxxxxxxxxxxxxxxxx"
export KEY_PAIR_NAME="your_keypair_name"

############################
# Debug prints
############################
echo "[env] loaded:"
echo "  USER_NAME=${USER_NAME}"
echo "  SERVERLESS_BALLISTA_DIR=${SERVERLESS_BALLISTA_DIR}"
echo "  DATAFUSION_DEPENDENCY_DIR=${DATAFUSION_DEPENDENCY_DIR}"
echo "  REGION_ID=${REGION_ID}"
echo "  SCHEDULER_HOST=${SCHEDULER_HOST}"
echo "  SCHEDULER_PORT=${SCHEDULER_PORT}"
