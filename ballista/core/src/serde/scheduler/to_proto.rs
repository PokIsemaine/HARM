// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use datafusion::error::DataFusionError;
use datafusion::execution::submit_context::{
    BenchmarkContext, BenchmarkType, ConstraintsContext, CustomResourceConfig,
    CustomResourceConfigs, QueryContext, ResourceContext, SubmitContext, SubmitMode,
};
use datafusion::physical_plan::metrics::{MetricValue, MetricsSet};
use std::convert::TryInto;

use crate::error::BallistaError;

use crate::serde::{protobuf, submit_context_pb};
use datafusion_proto::protobuf as datafusion_protobuf;

use crate::serde::scheduler::{
    Action, ExecutorData, ExecutorMetadata, ExecutorSpecification, PartitionId,
    PartitionLocation, PartitionStats,
};
use datafusion::physical_plan::Partitioning;
use protobuf::{action::ActionType, operator_metric, NamedCount, NamedGauge, NamedTime};

impl TryInto<protobuf::Action> for Action {
    type Error = BallistaError;

    fn try_into(self) -> Result<protobuf::Action, Self::Error> {
        match self {
            Action::FetchPartition {
                job_id,
                stage_id,
                partition_id,
                path,
                host,
                port,
            } => Ok(protobuf::Action {
                action_type: Some(ActionType::FetchPartition(protobuf::FetchPartition {
                    job_id,
                    stage_id: stage_id as u32,
                    partition_id: partition_id as u32,
                    path,
                    host,
                    port: port as u32,
                })),
                settings: vec![],
            }),
        }
    }
}

#[allow(clippy::from_over_into)]
impl Into<protobuf::PartitionId> for PartitionId {
    fn into(self) -> protobuf::PartitionId {
        protobuf::PartitionId {
            job_id: self.job_id,
            stage_id: self.stage_id as u32,
            partition_id: self.partition_id as u32,
        }
    }
}

impl TryInto<protobuf::PartitionLocation> for PartitionLocation {
    type Error = BallistaError;

    fn try_into(self) -> Result<protobuf::PartitionLocation, Self::Error> {
        Ok(protobuf::PartitionLocation {
            map_partition_id: self.map_partition_id as u32,
            partition_id: Some(self.partition_id.into()),
            executor_meta: Some(self.executor_meta.into()),
            partition_stats: Some(self.partition_stats.into()),
            path: self.path,
        })
    }
}

#[allow(clippy::from_over_into)]
impl Into<protobuf::PartitionStats> for PartitionStats {
    fn into(self) -> protobuf::PartitionStats {
        let none_value = -1_i64;
        protobuf::PartitionStats {
            num_rows: self.num_rows.map(|n| n as i64).unwrap_or(none_value),
            num_batches: self.num_batches.map(|n| n as i64).unwrap_or(none_value),
            num_bytes: self.num_bytes.map(|n| n as i64).unwrap_or(none_value),
            column_stats: vec![],
        }
    }
}

pub fn hash_partitioning_to_proto(
    output_partitioning: Option<&Partitioning>,
) -> Result<Option<datafusion_protobuf::PhysicalHashRepartition>, BallistaError> {
    match output_partitioning {
        Some(Partitioning::Hash(exprs, partition_count)) => {
            let default_codec =
                datafusion_proto::physical_plan::DefaultPhysicalExtensionCodec {};
            Ok(Some(datafusion_protobuf::PhysicalHashRepartition {
                hash_expr: exprs
                    .iter()
                    .map(|expr|datafusion_proto::physical_plan::to_proto::serialize_physical_expr(&expr.clone(), &default_codec))
                    .collect::<Result<Vec<_>, DataFusionError>>()?,
                partition_count: *partition_count as u64,
            }))
        }
        None => Ok(None),
        other => Err(BallistaError::General(format!(
            "scheduler::to_proto() invalid partitioning for ExecutePartition: {other:?}"
        ))),
    }
}

impl TryInto<protobuf::OperatorMetric> for &MetricValue {
    type Error = BallistaError;

    fn try_into(self) -> Result<protobuf::OperatorMetric, Self::Error> {
        match self {
            MetricValue::OutputBytes(count) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::OutputBytes(count.value() as u64)),
            }),
            MetricValue::OutputRows(count) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::OutputRows(count.value() as u64)),
            }),
            MetricValue::ElapsedCompute(time) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::ElapseTime(time.value() as u64)),
            }),
            MetricValue::SpillCount(count) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::SpillCount(count.value() as u64)),
            }),
            MetricValue::SpilledBytes(count) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::SpilledBytes(count.value() as u64)),
            }),
            MetricValue::SpilledRows(count) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::SpilledRows(count.value() as u64)),
            }),
            MetricValue::CurrentMemoryUsage(gauge) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::CurrentMemoryUsage(
                    gauge.value() as u64
                )),
            }),
            MetricValue::Count { name, count } => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::Count(NamedCount {
                    name: name.to_string(),
                    value: count.value() as u64,
                })),
            }),
            MetricValue::Gauge { name, gauge } => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::Gauge(NamedGauge {
                    name: name.to_string(),
                    value: gauge.value() as u64,
                })),
            }),
            MetricValue::Time { name, time } => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::Time(NamedTime {
                    name: name.to_string(),
                    value: time.value() as u64,
                })),
            }),
            MetricValue::StartTimestamp(timestamp) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::StartTimestamp(
                    timestamp
                        .value()
                        .and_then(|m| m.timestamp_nanos_opt())
                        .unwrap_or(0),
                )),
            }),
            MetricValue::EndTimestamp(timestamp) => Ok(protobuf::OperatorMetric {
                metric: Some(operator_metric::Metric::EndTimestamp(
                    timestamp
                        .value()
                        .and_then(|m| m.timestamp_nanos_opt())
                        .unwrap_or(0),
                )),
            }),
        }
    }
}

impl TryInto<protobuf::OperatorMetricsSet> for MetricsSet {
    type Error = BallistaError;

    fn try_into(self) -> Result<protobuf::OperatorMetricsSet, Self::Error> {
        let metrics = self
            .iter()
            .map(|m| m.value().try_into())
            .collect::<Result<Vec<_>, BallistaError>>()?;
        Ok(protobuf::OperatorMetricsSet { metrics })
    }
}

#[allow(clippy::from_over_into)]
impl Into<protobuf::ExecutorMetadata> for ExecutorMetadata {
    fn into(self) -> protobuf::ExecutorMetadata {
        protobuf::ExecutorMetadata {
            id: self.id,
            executor_name: self.executor_name,
            host: self.host,
            port: self.port as u32,
            grpc_port: self.grpc_port as u32,
            ecs_instance_id: self.ecs_instance_id,
            specification: Some(self.specification.into()),
        }
    }
}

#[allow(clippy::from_over_into)]
impl Into<protobuf::ExecutorSpecification> for ExecutorSpecification {
    fn into(self) -> protobuf::ExecutorSpecification {
        protobuf::ExecutorSpecification {
            resources: vec![protobuf::ExecutorResource {
                vm_spec_id: self.vm_spec_id.clone(),
                resource: Some(protobuf::executor_resource::Resource::TaskSlots(
                    self.task_slots,
                )),
            }],
        }
    }
}

struct ExecutorResourcePair {
    total: protobuf::executor_resource::Resource,
    available: protobuf::executor_resource::Resource,
}

#[allow(clippy::from_over_into)]
impl Into<protobuf::ExecutorData> for ExecutorData {
    fn into(self) -> protobuf::ExecutorData {
        protobuf::ExecutorData {
            executor_id: self.executor_id,
            executor_name: self.executor_name,
            resources: vec![ExecutorResourcePair {
                total: protobuf::executor_resource::Resource::TaskSlots(
                    self.total_task_slots,
                ),
                available: protobuf::executor_resource::Resource::TaskSlots(
                    self.available_task_slots,
                ),
            }]
            .into_iter()
            .map(|r| protobuf::ExecutorResourcePair {
                total: Some(protobuf::ExecutorResource {
                    vm_spec_id: self.vm_spec_id.clone(),
                    resource: Some(r.total),
                }),
                available: Some(protobuf::ExecutorResource {
                    vm_spec_id: self.vm_spec_id.clone(),
                    resource: Some(r.available),
                }),
            })
            .collect(),
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<SubmitMode> for submit_context_pb::SubmitModePb {
    fn from(mode: SubmitMode) -> submit_context_pb::SubmitModePb {
        match mode {
            SubmitMode::Collect => submit_context_pb::SubmitModePb::CollectMode,
            SubmitMode::Execute => submit_context_pb::SubmitModePb::ExecuteMode,
            SubmitMode::Prepare => submit_context_pb::SubmitModePb::PrepareMode,
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<BenchmarkType> for submit_context_pb::BenchmarkTypePb {
    fn from(benchmark_type: BenchmarkType) -> submit_context_pb::BenchmarkTypePb {
        match benchmark_type {
            BenchmarkType::TPCDS => submit_context_pb::BenchmarkTypePb::Tpcds,
            BenchmarkType::TPCH => submit_context_pb::BenchmarkTypePb::Tpch,
            BenchmarkType::CK => submit_context_pb::BenchmarkTypePb::Ck,
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<QueryContext> for submit_context_pb::QueryContextPb {
    fn from(context: QueryContext) -> submit_context_pb::QueryContextPb {
        submit_context_pb::QueryContextPb {
            id: context.id,
            query_id: context.query_id,
            query_name: context.query_name,
            sql: context.sql,
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<BenchmarkContext> for submit_context_pb::BenchmarkContextPb {
    fn from(context: BenchmarkContext) -> submit_context_pb::BenchmarkContextPb {
        submit_context_pb::BenchmarkContextPb {
            benchmark_type: submit_context_pb::BenchmarkTypePb::from(
                context.benchmark_type,
            ) as i32,
            benchmark_name: context.benchmark_name,
            sf: context.sf,
            partition_count: context.partition_count,
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<CustomResourceConfig> for submit_context_pb::CustomResourceConfigPb {
    fn from(context: CustomResourceConfig) -> submit_context_pb::CustomResourceConfigPb {
        submit_context_pb::CustomResourceConfigPb {
            stage_id: context.stage_id,
            vm_type_name: context.vm_type_name,
            stage_vm_count: context.stage_vm_count,
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<CustomResourceConfigs> for submit_context_pb::CustomResourceConfigsPb {
    fn from(
        context: CustomResourceConfigs,
    ) -> submit_context_pb::CustomResourceConfigsPb {
        submit_context_pb::CustomResourceConfigsPb {
            configs: context.configs.into_iter().map(Into::into).collect(),
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<ResourceContext> for submit_context_pb::ResourceContextPb {
    fn from(context: ResourceContext) -> submit_context_pb::ResourceContextPb {
        submit_context_pb::ResourceContextPb {
            vm_type_name: context.vm_type_name,
            stage_vm_count: context.stage_vm_count,
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<ConstraintsContext> for submit_context_pb::ConstraintsContextPb {
    fn from(context: ConstraintsContext) -> submit_context_pb::ConstraintsContextPb {
        submit_context_pb::ConstraintsContextPb {
            expect_min_runtime: context.expect_min_runtime,
            expect_max_runtime: context.expect_max_runtime,
            expect_min_cost: context.expect_min_cost,
            expect_max_cost: context.expect_max_cost,
        }
    }
}

#[allow(clippy::from_over_into)]
impl From<SubmitContext> for submit_context_pb::SubmitContextPb {
    fn from(context: SubmitContext) -> submit_context_pb::SubmitContextPb {
        submit_context_pb::SubmitContextPb {
            submit_mode: submit_context_pb::SubmitModePb::from(context.submit_mode)
                .into(),
            benchmark_context: context.benchmark_context.map(|bc| bc.into()),
            query_context: context.query_context.map(|qc| qc.into()),
            resource_context: context.resource_context.map(|rc| rc.into()),
            custom_resource_configs: context
                .custom_resource_configs
                .map(|crc| crc.into()),
            submit_timestamp: context.submit_timestamp,
            constraints_context: context.constraints_context.map(|cc| cc.into()),
        }
    }
}
