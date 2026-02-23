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

//! Implementation of ballista physical plan display with metrics. See
//! [`crate::physical_plan::displayable`] for examples of how to
//! format

use ballista_core::utils::collect_plan_metrics;
use chrono::Utc;
use datafusion::common::stats::Precision;
use datafusion::execution::submit_context::{SubmitContext, SubmitMode};
use datafusion::logical_expr::{StringifiedPlan, ToStringifiedPlan};
use datafusion::physical_plan::metrics::MetricsSet;
use datafusion::physical_plan::{
    accept, csv_accept, metrics_accept, CsvExecutionPlanVisitor, CsvMetricsRow,
    CsvVisitorResult, DisplayFormatType, ExecutionPlan, ExecutionPlanVisitor,
    ExplainCsvRow, MetricsExecutionPlanVisitor,
};
use log::{error, info};
use std::boxed::Box;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::sync::Mutex;
use std::{env, fmt};
use tar::Header;
use users::{Groups, Users, UsersCache};

pub static OUTPUT_MAP: Mutex<BTreeMap<String, Box<dyn Write + Sync + Send>>> =
    Mutex::new(BTreeMap::new());

pub fn print_stage_metrics(
    job_id: &str,
    stage_id: usize,
    plan: &dyn ExecutionPlan,
    stage_metrics: &[MetricsSet],
) {
    // The plan_metrics collected here is a snapshot clone from the plan metrics.
    // They are all empty now and need to combine with the stage metrics in the ExecutionStages
    // Each MetricsSet corresponds to metrics for a plan node
    let mut plan_metrics = collect_plan_metrics(plan);
    // Merge stage execution metrics (stage_metrics) into plan metrics (plan_metrics)
    if plan_metrics.len() == stage_metrics.len() {
        plan_metrics.iter_mut().zip(stage_metrics).for_each(
            |(plan_metric, stage_metric)| {
                stage_metric
                    .iter()
                    .for_each(|s| plan_metric.push(s.clone()));
            },
        );

        info!(
            "=== [{}/{}] Stage finished, physical plan with metrics ===\n{}\n",
            job_id,
            stage_id,
            DisplayableBallistaExecutionPlan::new(plan, &plan_metrics).indent()
        );
    } else {
        error!("Fail to combine stage metrics to plan for stage [{}/{}],  plan metrics array size {} does not equal
                to the stage metrics array size {}", job_id, stage_id, plan_metrics.len(), stage_metrics.len());
    }
}

pub fn get_stage_metrics(
    job_id: &str,
    stage_id: usize,
    plan: &dyn ExecutionPlan,
    stage_metrics: &[MetricsSet],
) -> Result<HashMap<usize, CsvMetricsRow>, String> {
    // The plan_metrics collected here is a snapshot clone from the plan metrics.
    // They are all empty now and need to combine with the stage metrics in the ExecutionStages
    let mut plan_metrics = collect_plan_metrics(plan);

    if plan_metrics.len() == stage_metrics.len() {
        plan_metrics.iter_mut().zip(stage_metrics).for_each(
            |(plan_metric, stage_metric)| {
                stage_metric
                    .iter()
                    .for_each(|s| plan_metric.push(s.clone()));
            },
        );

        DisplayableBallistaExecutionPlan::new(plan, &plan_metrics)
            .get_metrics(job_id.to_string(), stage_id)
    } else {
        Err(format!("get_stage_metrics fail"))
    }
}

pub fn print_stage_metrics_csv(
    job_id: &str,
    job_name: &str,
    stage_id: usize,
    submit_context: Option<SubmitContext>,
    plan: &dyn ExecutionPlan,
    stage_metrics: &[MetricsSet],
) {
    if matches!(
        submit_context.as_ref().map(|ctx| &ctx.submit_mode),
        Some(SubmitMode::Prepare)
    ) {
        info!(
            "Job {} is in prepare mode, not writing output to CSV",
            job_id
        );
        return;
    }
    // The plan_metrics collected here is a snapshot clone from the plan metrics.
    // They are all empty now and need to combine with the stage metrics in the ExecutionStages
    let mut plan_metrics = collect_plan_metrics(plan);

    if plan_metrics.len() == stage_metrics.len() {
        plan_metrics.iter_mut().zip(stage_metrics).for_each(
            |(plan_metric, stage_metric)| {
                stage_metric
                    .iter()
                    .for_each(|s| plan_metric.push(s.clone()));
            },
        );
        let mut result = Vec::new();
        let csv_dir = format!(
            "{}/train_data/{}/",
            env::var("SERVERLESS_BALLISTA_DIR").unwrap(),
            submit_context
                .as_ref()
                .and_then(|submit_ctx| submit_ctx.job_record_name())
                .unwrap_or(job_id.to_string()),
        );
        let _ = fs::create_dir_all(&csv_dir);
        let _ = DisplayableBallistaExecutionPlan::new(plan, &plan_metrics).csv(
            job_id.to_string(),
            job_name.to_string(),
            stage_id,
            &mut result,
            &csv_dir,
        );
    } else {
        error!("Fail to combine stage metrics to plan for stage [{}/{}],  plan metrics array size {} does not equal
                to the stage metrics array size {}", job_id, stage_id, plan_metrics.len(), stage_metrics.len());
    }
}

pub fn print_task_metrics_csv(
    job_id: &str,
    job_name: &str,
    stage_id: usize,
    task_id: String,
    submit_context: Option<SubmitContext>,
    plan: &dyn ExecutionPlan,
    task_metrics: &[MetricsSet],
) {
    if matches!(
        submit_context.as_ref().map(|ctx| &ctx.submit_mode),
        Some(SubmitMode::Prepare)
    ) {
        info!(
            "Job {} is in prepare mode, not writing output to CSV",
            job_id
        );
        return;
    }
    // The plan_metrics collected here is a snapshot clone from the plan metrics.
    // They are all empty now and need to combine with the stage metrics in the ExecutionStages
    let mut plan_metrics = collect_plan_metrics(plan);
    if plan_metrics.len() == task_metrics.len() {
        plan_metrics.iter_mut().zip(task_metrics).for_each(
            |(plan_metric, task_metric)| {
                task_metric.iter().for_each(|s| plan_metric.push(s.clone()));
            },
        );
        let mut result = Vec::new();
        let csv_dir = format!(
            "{}/train_data/{}/task_metrics/",
            env::var("SERVERLESS_BALLISTA_DIR").unwrap(),
            submit_context
                .as_ref()
                .and_then(|submit_ctx| submit_ctx.job_record_name())
                .unwrap_or(job_id.to_string())
        );
        let _ = fs::create_dir_all(&csv_dir);
        let _ = DisplayableBallistaExecutionPlan::new(plan, &plan_metrics).task_csv(
            job_id.to_string(),
            job_name.to_string(),
            stage_id,
            task_id,
            &mut result,
            &csv_dir,
        );
    } else {
        error!("Fail to combine stage metrics to plan for stage [{}/{}],  plan metrics array size {} does not equal
                to the stage metrics array size {}", job_id, stage_id, plan_metrics.len(), task_metrics.len());
    }
}

/// Wraps an `ExecutionPlan` to display this plan with metrics collected/aggregated.
/// The metrics must be collected in the same order as how we visit and display the plan.
pub struct DisplayableBallistaExecutionPlan<'a> {
    inner: &'a dyn ExecutionPlan,
    metrics: &'a Vec<MetricsSet>,
}

pub fn init_tar_header(header: &mut Header) {
    let user_cache = UsersCache::new();
    header.set_mtime(Utc::now().timestamp() as u64);
    header.set_uid(user_cache.get_current_uid().into());
    header.set_gid(user_cache.get_current_gid().into());
    header.set_mode(0o664);
    if let Some(gnu) = header.as_gnu_mut() {
        gnu.set_device_major(0);
        gnu.set_device_minor(0);
    }
}

impl<'a> DisplayableBallistaExecutionPlan<'a> {
    /// Create a wrapper around an [`'ExecutionPlan'] which can be
    /// pretty printed with aggregated metrics.
    pub fn new(inner: &'a dyn ExecutionPlan, metrics: &'a Vec<MetricsSet>) -> Self {
        Self { inner, metrics }
    }

    /// Return a `format`able structure that produces a single line
    /// per node.
    ///
    /// ```text
    /// ProjectionExec: expr=[a]
    ///   CoalesceBatchesExec: target_batch_size=4096
    ///     FilterExec: a < 5
    ///       RepartitionExec: partitioning=RoundRobinBatch(16)
    ///         CsvExec: source=...",
    /// ```
    pub fn indent(&self) -> impl fmt::Display + 'a {
        struct Wrapper<'a> {
            plan: &'a dyn ExecutionPlan,
            metrics: &'a Vec<MetricsSet>,
        }
        impl fmt::Display for Wrapper<'_> {
            fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
                let t = DisplayFormatType::Default;
                let mut visitor = IndentVisitor {
                    t,
                    f,
                    indent: 0,
                    metrics: self.metrics,
                    metric_index: 0,
                };
                accept(self.plan, &mut visitor)
            }
        }
        Wrapper {
            plan: self.inner,
            metrics: self.metrics,
        }
    }

    pub fn get_metrics(
        &self,
        job_id: String,
        stage_id: usize,
    ) -> Result<HashMap<usize, CsvMetricsRow>, String> {
        let mut visitor = MetricsVisitor {
            _job_id: job_id,
            _stage_id: stage_id,
            metrics: self.metrics,
            metric_index: 0,
        };
        let mut result = HashMap::new();
        let _ = metrics_accept(self.inner, &mut visitor, &mut result);
        Ok(result)
    }

    pub fn csv(
        &self,
        job_id: String,
        job_name: String,
        stage_id: usize,
        result: &mut Vec<ExplainCsvRow>,
        csv_dir: &str,
    ) -> CsvVisitorResult {
        let stage_metrics_dir = format!("{}/stage_metrics", csv_dir);
        let success_plan_dir = format!("{}/success_plan", csv_dir);
        let _ = fs::create_dir_all(&stage_metrics_dir);
        let _ = fs::create_dir_all(&success_plan_dir);

        let metrics_csv_writer = csv::WriterBuilder::new().has_headers(true).from_writer(
            File::create(format!(
                "{}/stage{}_metrics.csv",
                stage_metrics_dir, stage_id
            ))
            .unwrap(),
        );
        let plan_csv_writer = csv::WriterBuilder::new().has_headers(true).from_writer(
            File::create(format!("{}/stage{}_plan.csv", success_plan_dir, stage_id))
                .unwrap(),
        );
        let mut visitor = CsvVisitor {
            job_id,
            job_name,
            stage_id,
            level: 0,
            plan_csv_writer: Some(plan_csv_writer),
            metrics_csv_writer,
            metrics: self.metrics,
            metric_index: 0,
        };
        csv_accept(self.inner, &mut visitor, result)
    }

    pub fn task_csv(
        &self,
        job_id: String,
        job_name: String,
        stage_id: usize,
        task_id: String,
        result: &mut Vec<ExplainCsvRow>,
        csv_dir: &str,
    ) -> CsvVisitorResult {
        let metrics_csv_writer = csv::WriterBuilder::new().has_headers(true).from_writer(
            File::create(format!(
                "{}stage{}_task{}_metrics.csv",
                csv_dir, stage_id, task_id
            ))
            .unwrap(),
        );
        let mut visitor = CsvVisitor {
            job_id,
            job_name,
            stage_id,
            level: 0,
            plan_csv_writer: None,
            metrics_csv_writer,
            metrics: self.metrics,
            metric_index: 0,
        };
        csv_accept(self.inner, &mut visitor, result)
    }
}

/// Formats plans with a single line per node.
struct IndentVisitor<'a, 'b> {
    /// How to format each node
    t: DisplayFormatType,
    /// Write to this formatter
    f: &'a mut fmt::Formatter<'b>,
    /// Indent size
    indent: usize,
    /// The metrics along with the plan
    metrics: &'a Vec<MetricsSet>,
    /// The metric index
    metric_index: usize,
}

impl ExecutionPlanVisitor for IndentVisitor<'_, '_> {
    type Error = fmt::Error;
    fn pre_visit(
        &mut self,
        plan: &dyn ExecutionPlan,
    ) -> std::result::Result<bool, Self::Error> {
        write!(self.f, "{:indent$}", "", indent = self.indent * 2)?;
        plan.fmt_as(self.t, self.f)?;
        if let Some(metrics) = self.metrics.get(self.metric_index) {
            let metrics = metrics.aggregate_by_name().sorted_for_display();
            // .timestamps_removed();
            write!(self.f, ", metrics=[{metrics}]")?;
        } else {
            write!(self.f, ", metrics=[]")?;
        }
        writeln!(self.f)?;
        self.indent += 1;
        self.metric_index += 1;
        Ok(true)
    }

    fn post_visit(&mut self, _plan: &dyn ExecutionPlan) -> Result<bool, Self::Error> {
        self.indent -= 1;
        Ok(true)
    }
}

impl ToStringifiedPlan for DisplayableBallistaExecutionPlan<'_> {
    fn to_stringified(
        &self,
        plan_type: datafusion::logical_expr::PlanType,
    ) -> StringifiedPlan {
        StringifiedPlan::new(plan_type, self.indent().to_string())
    }
}

struct MetricsVisitor<'a> {
    _job_id: String,
    _stage_id: usize,
    metrics: &'a Vec<MetricsSet>,
    metric_index: usize,
}

impl MetricsExecutionPlanVisitor for MetricsVisitor<'_> {
    type Error = String;

    fn pre_visit(
        &mut self,
        plan: &dyn ExecutionPlan,
        curr_id: usize,
        parent_id: usize,
        result: &mut HashMap<usize, CsvMetricsRow>,
    ) -> Result<bool, Self::Error> {
        let mut explain_csv_row = ExplainCsvRow::new()
            .with_current_op_id(curr_id)
            .with_parent_op_id(parent_id);
        plan.csv_as(&mut explain_csv_row)?;
        let operator_type = explain_csv_row.operator_type.clone();
        let metrics_csv_row: CsvMetricsRow =
            if let Some(metrics) = self.metrics.get(self.metric_index) {
                metrics
                    .aggregate_by_name()
                    .sorted_for_display()
                    .csv(&operator_type)
            } else {
                CsvMetricsRow::default() // Provide a default value for CsvMetrics
            };
        self.metric_index += 1;
        result.insert(curr_id, metrics_csv_row);
        Ok(true)
    }

    fn post_visit(
        &mut self,
        _plan: &dyn ExecutionPlan,
        _curr_id: usize,
        _parent_id: usize,
        _result: &mut HashMap<usize, CsvMetricsRow>,
    ) -> Result<bool, Self::Error> {
        Ok(true)
    }
}

struct CsvVisitor<'a, W: Write> {
    job_id: String,
    job_name: String,
    stage_id: usize,
    level: usize, // TODO: remove this
    plan_csv_writer: Option<csv::Writer<W>>,
    metrics_csv_writer: csv::Writer<W>,
    metrics: &'a Vec<MetricsSet>,
    metric_index: usize,
}

impl<W: Write> CsvExecutionPlanVisitor for CsvVisitor<'_, W> {
    type Error = String;
    fn pre_visit(
        &mut self,
        plan: &dyn ExecutionPlan,
        curr_id: usize,
        parent_id: usize,
        _result: &mut Vec<ExplainCsvRow>,
    ) -> Result<bool, Self::Error> {
        let mut explain_csv_row = ExplainCsvRow::new()
            .with_job_id(self.job_id.clone())
            .with_job_name(self.job_name.clone())
            .with_stage_id(self.stage_id)
            .with_current_op_id(curr_id)
            .with_parent_op_id(parent_id);
        plan.csv_as(&mut explain_csv_row)?;
        let operator_type = explain_csv_row.operator_type.clone();

        let stats = plan.statistics().map_err(|e| e.to_string())?;
        explain_csv_row.stat_num_rows = stats.num_rows.to_string();
        explain_csv_row.stat_total_byte_size = stats.total_byte_size.to_string();
        explain_csv_row.column_stats = stats
            .column_statistics
            .iter()
            .enumerate()
            .map(|(i, cs)| {
                let s = format!("(Col[{}]:", i);
                let s = if cs.min_value != Precision::Absent {
                    format!("{} Min={}", s, cs.min_value)
                } else {
                    s
                };
                let s = if cs.max_value != Precision::Absent {
                    format!("{} Max={}", s, cs.max_value)
                } else {
                    s
                };
                let s = if cs.sum_value != Precision::Absent {
                    format!("{} Sum={}", s, cs.sum_value)
                } else {
                    s
                };
                let s = if cs.null_count != Precision::Absent {
                    format!("{} Null={}", s, cs.null_count)
                } else {
                    s
                };
                let s = if cs.distinct_count != Precision::Absent {
                    format!("{} Distinct={}", s, cs.distinct_count)
                } else {
                    s
                };
                s + ")"
            })
            .collect::<Vec<_>>()
            .join(",");
        if let Some(plan_csv_writer) = &mut self.plan_csv_writer {
            plan_csv_writer.serialize(explain_csv_row).unwrap();
        }
        let mut metrics_csv_row: CsvMetricsRow =
            if let Some(metrics) = self.metrics.get(self.metric_index) {
                metrics
                    .aggregate_by_name()
                    .sorted_for_display()
                    .csv(&operator_type)
            } else {
                CsvMetricsRow::default() // Provide a default value for CsvMetrics
            };
        metrics_csv_row.operator_type = operator_type.clone();

        self.metric_index += 1;
        self.metrics_csv_writer.serialize(metrics_csv_row).unwrap();

        self.level += 1;
        Ok(true)
    }

    fn post_visit(
        &mut self,
        _plan: &dyn ExecutionPlan,
        _curr_id: usize,
        _parent_id: usize,
    ) -> Result<bool, Self::Error> {
        self.level -= 1;
        if self.level == 0 {
            if let Some(plan_csv_writer) = &mut self.plan_csv_writer {
                plan_csv_writer.flush().unwrap();
            }
            self.metrics_csv_writer.flush().unwrap();
        }
        Ok(true)
    }
}
