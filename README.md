````markdown
# Serverless Ballista

This repository provides the implementation and artifact for our paper. It describes how to build a reproducible Alibaba Cloud ECS image for the scheduler node, and how to launch the three runtime components (scheduler, brain_server, client).

---

## 1. Components

- **Scheduler** (`ballista-scheduler`): Rust service coordinating query execution and task distribution.
- **brain_server**: Python service providing runtime prediction / scheduling logic used by the scheduler.
- **Client** (`demo`): Rust binary that submits benchmark queries to the scheduler.

---

## 2. Alibaba Cloud Setup

### 2.1 ECS
- **OS**: Ubuntu 22.04 (64-bit)
- Configure a **Security Group** allowing:
  - SSH access
  - Scheduler gRPC port (default: `50050`, adjust if you change it)

### 2.2 RAM Permissions

Create a RAM user and attach the following policy, then create an **AccessKey ID / Secret** for API usage.

```json
{
  "Version": "1",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ecs:DescribePrice",
        "ecs:DescribeInstances",
        "ecs:RunInstances",
        "vpc:DescribeVSwitches",
        "ecs:DescribeInstanceStatus",
        "ecs:DescribeInstancesFullStatus",
        "ecs:DeleteInstances",
        "ecs:CreateAutoProvisioningGroup",
        "ecs:DescribeAutoProvisioningGroups",
        "ecs:DeleteAutoProvisioningGroup"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": "oss:*",
      "Resource": "*"
    }
  ]
}
````

---

## 3. Build a Scheduler Image

This section describes the standard workflow to produce a new ECS image that includes the latest code and binaries.

### 3.1 Clone the code

Clone both repositories into your home directory:

```bash
cd ~
git clone https://github.com/PokIsemaine/datafusion-ballista.git
git clone https://github.com/PokIsemaine/BallistaDF.git
```

> If you already cloned them previously and want to update, use `git pull` in each repo.

### 3.2 Configure environment variables

Create an environment file (recommended: `env.sh`) and source it:

```bash
source /path/to/env.sh
```

> The repository provides an `env.example.sh` template. Copy it to `env.sh` and fill in local values.
> Do not commit real secrets.

### 3.3 Build (install deps + compile)

#### Rust build

```bash
cd "$SERVERLESS_BALLISTA_DIR"
cargo build --release
```

#### Python deps (brain\_server)

Use Python 3.11. Example with Poetry:

```bash
cd "$BRAIN_SERVER_DIR"
poetry env use python3.11
poetry install --no-root
```

### 3.4 Package as an ECS image

1. Create a **snapshot** from the scheduler instance system disk.
2. Create a new **ECS image** from the snapshot.
3. Record the new **Image ID** (used in Section 4).

---

## 4. Launch: Scheduler → brain\_server → Client

### 4.1 Launch a scheduler instance from the image

Create a new ECS instance using the Image ID produced in Section 3.4.

### 4.2 Configure runtime environment variables

On the scheduler instance, export:

```bash
export SCHEDULER_HOST="172.19.xxx.xxx"
export SCHEDULER_PORT="50050"
export SCHEDULER_INSTANCE_ID="i-xxxxxxxxxxxxxxxxxxxx"
export IMAGE_ID="m-xxxxxxxxxxxxxxxxxxxx"
```

(Recommendation) put these into `env.sh` and `source env.sh`.

### 4.3 Start scheduler

Replace `--external-host` with the scheduler machine IP:

```bash
cd "$SERVERLESS_BALLISTA_DIR"
RUST_LOG=info ./target/release/ballista-scheduler \
  --external-host "$SCHEDULER_HOST" \
  --bind-port "$SCHEDULER_PORT" \
  --scheduler-policy push-staged \
  --task-distribution brain-server \
  > scheduler.log
```

### 4.4 Start brain\_server

All configs are under `bs_config/`. Example:

```bash
cd "$BRAIN_SERVER_DIR/src"
python brain_server.py -c ../bs_config/{ConfigName}.json
```

### 4.5 Start client (submit queries)

Example: TPCH SF=100 Query 1 (change `--query-id` for subsequent queries):

```bash
cd "$SERVERLESS_BALLISTA_DIR"
RUST_LOG=info ./target/release/demo \
  --host localhost \
  --port "$SCHEDULER_PORT" \
  --queries-file /home/zsl/datafusion-ballista/benchmarks/train_data_queries/tpch/tpch100_1.json \
  --query-id 1 \
  --scale 100
```

---

## 5. Repository Layout

```text
.
├── ballista/                     # Ballista core code (scheduler/executor, proto, etc.)
├── brain_server/                 # Python service (training + runtime prediction)
│   ├── bs_config/                # brain_server configs (JSON)
│   ├── logs/                     # brain_server logs (timestamped run directories)
│   └── src/                      # brain_server source code
├── benchmarks/                   # benchmark queries / workloads (e.g., TPCH)
├── target/                       # Rust build artifacts (after cargo build)
└── scheduler.log                 # scheduler stdout redirect (after launch)
```

---

```
```
