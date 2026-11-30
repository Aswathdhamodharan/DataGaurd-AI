export type NavSection =
  | 'overview'
  | 'datasets'
  | 'profiling'
  | 'quality'
  | 'anomalies'
  | 'prediction'
  | 'explainability'
  | 'cleaning'
  | 'evaluation'
  | 'reports'
  | 'settings';

export interface DatasetColumnMeta {
  name: string;
  dtype: string;
}

export interface DatasetSummary {
  id: string;
  name: string;
  description: string | null;
  original_filename: string;
  file_format: string;
  row_count: number;
  col_count: number;
  cleaned_row_count: number | null;
  cleaned_col_count: number | null;
  file_size_bytes: number;
  columns: DatasetColumnMeta[];
  is_sample: boolean;
  is_synthetic: boolean;
  source_origin: string | null;
  recommended_target: string | null;
  current_version: 'original' | 'cleaned';
  has_cleaned: boolean;
  created_at: string;
  latest_quality_score: number | null;
  latest_anomaly_count: number | null;
  latest_best_model: string | null;
  latest_best_metrics: Record<string, any> | null;
}

export interface DatasetProfile {
  overview: {
    total_rows: number;
    total_columns: number;
    numerical_count: number;
    categorical_count: number;
    datetime_count: number;
    identifier_count: number;
    missing_cells: number;
    missing_pct: number;
    duplicate_rows: number;
    duplicate_pct: number;
    numerical_columns: string[];
    categorical_columns: string[];
    datetime_columns: string[];
    identifier_columns: string[];
  };
  summary_text: string;
  column_stats: Array<{
    column: string;
    dtype: string;
    inferred_role: string;
    non_null_count: number;
    missing_count: number;
    missing_pct: number;
    unique_count: number;
    cardinality_ratio: number;
    mode: any;
    mean: number | null;
    median: number | null;
    std: number | null;
    min: number | null;
    q25: number | null;
    q75: number | null;
    max: number | null;
  }>;
  missing_by_column: Array<{
    column: string;
    missing_count: number;
    missing_pct: number;
  }>;
  numerical_distributions: Array<{
    column: string;
    bins: Array<{ bin: string; min: number; max: number; count: number }>;
  }>;
  categorical_distributions: Array<{
    column: string;
    categories: Array<{ label: string; count: number }>;
  }>;
  correlation_matrix: {
    columns: string[];
    matrix: number[][];
  };
}

export interface ValidationRule {
  id: string;
  column_name: string;
  rule_type: 'non_negative' | 'range' | 'allowed_values' | 'date_format' | 'regex_format' | 'not_null' | 'unique';
  params: Record<string, any>;
  severity: 'Critical' | 'High' | 'Medium' | 'Low';
  description: string | null;
  enabled: boolean;
}

export interface DataQualityIssue {
  id?: string;
  issue_code: string;
  column_name: string;
  category: string;
  description: string;
  affected_count: number;
  severity: 'Critical' | 'High' | 'Medium' | 'Low';
  suggested_correction: string;
  sample_row_ids: number[];
}

export interface QualityResult {
  scores: {
    overall_score: number;
    completeness_score: number;
    uniqueness_score: number;
    validity_score: number;
    consistency_score: number;
  };
  formula_breakdown: {
    formula: string;
    dimensions: Array<{
      name: string;
      weight: number;
      score: number;
      weighted_contribution: number;
      detail: string;
    }>;
  };
  severity_counts: Record<string, number>;
  total_issues: number;
  issues: DataQualityIssue[];
  problematic_columns: Array<{
    column: string;
    issue_count: number;
    affected_records: number;
    max_severity: string;
  }>;
  recommendations: string[];
}

export interface AnomalyResult {
  id: string;
  version?: string;
  algorithm: string;
  contamination: number;
  total_analyzed: number;
  anomaly_count: number;
  normal_count: number;
  anomaly_percentage: number;
  features_used: string[];
  score_histogram: Array<{
    range: string;
    normal_count: number;
    anomaly_count: number;
  }>;
  top_anomalies: Array<{
    row_index: number;
    anomaly_score: number;
    raw_model_score: number;
    contributing_columns: Array<{
      column: string;
      z_score: number;
      direction: string;
      value: any;
    }>;
    record: Record<string, any>;
  }>;
  disclaimer: string;
}

export interface ModelEvaluationEntry {
  id?: string;
  model_name: string;
  is_best: boolean;
  metrics: Record<string, any>;
  feature_importance: Array<{
    feature: string;
    importance: number;
    raw_importance: number;
  }>;
  shap_summary?: {
    method?: string;
    global_importance?: Array<{
      feature: string;
      mean_abs_shap: number;
      normalized_importance: number;
    }>;
  };
}

export interface MLTrainingRun {
  training_run_id: string;
  dataset_id?: string;
  version: string;
  target_column: string;
  task_type: string;
  feature_columns: string[];
  excluded_columns: string[];
  test_size: number;
  random_seed: number;
  selection_metric: string;
  best_model_name: string;
  risk_distribution: Record<string, number>;
  leakage_warnings: string[];
  status: string;
  created_at?: string;
  models: ModelEvaluationEntry[];
}

export interface ExplanationResponse {
  row_index: number;
  method_used: string;
  predicted_outcome: string | number;
  risk_probability: number | null;
  base_value: number;
  contributions: Array<{
    feature: string;
    feature_value: any;
    contribution: number;
    abs_contribution: number;
    direction: 'increases_risk' | 'decreases_risk';
  }>;
  narrative_explanation: string;
  epistemic_note: string;
  record_values: Record<string, any>;
  training_run_id: string;
  model_name: string;
  target_column: string;
}

export interface CleaningHistoryItem {
  id: string;
  step_order: number;
  operation_type: string;
  column_name: string | null;
  params: Record<string, any>;
  previous_summary: string;
  new_summary: string;
  affected_rows: number;
  reverted: boolean;
  created_at: string;
}

export interface ComparisonResponse {
  quality_comparison: {
    before: Record<string, number>;
    after: Record<string, number>;
    deltas: Record<string, number>;
  };
  ml_comparison: {
    target_column: string;
    task_type: string;
    selection_metric: string;
    best_before_model: string;
    best_after_model: string;
    outcome_status: 'improved' | 'declined' | 'remained_similar';
    model_pairs: Array<{
      model_name: string;
      before_metrics: Record<string, any>;
      after_metrics: Record<string, any>;
      deltas: Record<string, number>;
    }>;
    split_preserved: boolean;
  } | null;
  analytical_summary: string;
}

export interface DatasetDetailPayload {
  dataset: DatasetSummary;
  profile: DatasetProfile | null;
  quality: QualityResult | null;
  rules: ValidationRule[];
  anomaly: AnomalyResult | null;
  latest_ml_run: MLTrainingRun | null;
  reports: Array<{
    id: string;
    report_format: string;
    file_size_bytes: number;
    created_at: string;
  }>;
}

export interface WorkspaceSettings {
  theme: 'dark' | 'light';
  max_upload_mb: number;
  default_contamination: number;
  default_random_seed: number;
}
