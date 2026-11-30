import type {
  AnomalyResult,
  CleaningHistoryItem,
  ComparisonResponse,
  DatasetDetailPayload,
  DatasetProfile,
  DatasetSummary,
  ExplanationResponse,
  MLTrainingRun,
  QualityResult,
  ValidationRule,
  WorkspaceSettings,
} from '../types/dataguard';

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  for (let attempt = 0; attempt < 20; attempt++) {
    const res = await fetch(url, options);
    if (res.status === 503) {
      try {
        const body = await res.clone().json();
        if (body?.initializing) {
          await new Promise((r) => setTimeout(r, 1500));
          continue;
        }
      } catch {
        // fall through to error handler
      }
    }
    if (!res.ok) {
      let message = `Request failed (${res.status})`;
      try {
        const data = await res.json();
        message = data.detail || data.message || message;
      } catch {
        const txt = await res.text();
        if (txt) message = txt;
      }
      throw new Error(message);
    }
    return res.json() as Promise<T>;
  }
  throw new Error('Backend ML service took too long to initialize. Please retry.');
}

export const api = {
  getSamples: () =>
    request<{ samples: Array<{ key: string; filename: string; name: string; description: string; recommended_target: string }> }>('/api/samples'),

  loadSample: (sampleKey: string) =>
    request<DatasetSummary>(`/api/datasets/load-sample/${encodeURIComponent(sampleKey)}`, { method: 'POST' }),

  listDatasets: () => request<{ datasets: DatasetSummary[] }>('/api/datasets'),

  getDatasetDetail: (datasetId: string) =>
    request<DatasetDetailPayload>(`/api/datasets/${encodeURIComponent(datasetId)}`),

  uploadDataset: (file: File, name?: string) => {
    const form = new FormData();
    form.append('file', file);
    if (name) form.append('name', name);
    return request<DatasetSummary>('/api/datasets/upload', {
      method: 'POST',
      body: form,
    });
  },

  previewDataset: (
    datasetId: string,
    params: {
      version?: 'original' | 'cleaned';
      page?: number;
      page_size?: number;
      search?: string;
      sort_by?: string;
      sort_dir?: 'asc' | 'desc';
      filter_col?: string;
      filter_val?: string;
    }
  ) => {
    const qs = new URLSearchParams();
    if (params.version) qs.set('version', params.version);
    if (params.page) qs.set('page', String(params.page));
    if (params.page_size) qs.set('page_size', String(params.page_size));
    if (params.search) qs.set('search', params.search);
    if (params.sort_by) qs.set('sort_by', params.sort_by);
    if (params.sort_dir) qs.set('sort_dir', params.sort_dir);
    if (params.filter_col) qs.set('filter_col', params.filter_col);
    if (params.filter_val) qs.set('filter_val', params.filter_val);
    return request<{
      version: string;
      columns: string[];
      dtypes: Record<string, string>;
      page: number;
      page_size: number;
      total_rows: number;
      filtered_rows: number;
      total_pages: number;
      rows: Array<Record<string, any>>;
    }>(`/api/datasets/${encodeURIComponent(datasetId)}/preview?${qs.toString()}`);
  },

  runProfile: (datasetId: string, version: 'original' | 'cleaned' = 'original') =>
    request<DatasetProfile>(`/api/datasets/${encodeURIComponent(datasetId)}/profile?version=${version}`, { method: 'POST' }),

  runQualityCheck: (datasetId: string, version: 'original' | 'cleaned' = 'original') =>
    request<QualityResult>(`/api/datasets/${encodeURIComponent(datasetId)}/quality-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version }),
    }),

  addRule: (
    datasetId: string,
    rule: {
      column_name: string;
      rule_type: ValidationRule['rule_type'];
      params: Record<string, any>;
      severity: ValidationRule['severity'];
      description?: string;
    }
  ) =>
    request<{ id: string; rules: ValidationRule[] }>(`/api/datasets/${encodeURIComponent(datasetId)}/rules`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(rule),
    }),

  deleteRule: (datasetId: string, ruleId: string) =>
    request<{ rules: ValidationRule[] }>(`/api/datasets/${encodeURIComponent(datasetId)}/rules/${encodeURIComponent(ruleId)}`, {
      method: 'DELETE',
    }),

  runAnomalyDetection: (
    datasetId: string,
    payload: {
      version: 'original' | 'cleaned';
      algorithm: 'isolation_forest' | 'lof';
      contamination: number;
      feature_columns?: string[];
      random_seed?: number;
    }
  ) =>
    request<AnomalyResult>(`/api/datasets/${encodeURIComponent(datasetId)}/anomaly-detection`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  trainModelsAsync: (
    datasetId: string,
    payload: {
      version: 'original' | 'cleaned';
      target_column: string;
      task_type: string;
      feature_columns?: string[];
      excluded_columns?: string[];
      test_size: number;
      random_seed: number;
      selection_metric: string;
    }
  ) =>
    request<{ job_id: string; status: string; progress_message: string }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/train-model?async_mode=true`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),

  getJobStatus: (jobId: string) =>
    request<{
      job_id: string;
      status: 'Pending' | 'Processing' | 'Completed' | 'Failed';
      progress_message: string;
      result?: MLTrainingRun;
      error_message?: string;
    }>(`/api/jobs/${encodeURIComponent(jobId)}`),

  predict: (
    datasetId: string,
    payload: {
      training_run_id?: string;
      model_name?: string;
      records?: Array<Record<string, any>>;
      row_indices?: number[];
      version?: 'original' | 'cleaned';
    }
  ) =>
    request<{
      training_run_id: string;
      model_name: string;
      target_column: string;
      predictions: Array<{
        row_index?: number;
        prediction: string | number;
        risk_probability: number | null;
        probabilities: Record<string, number>;
      }>;
    }>(`/api/datasets/${encodeURIComponent(datasetId)}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  explainRecord: (
    datasetId: string,
    payload: {
      training_run_id?: string;
      model_name?: string;
      row_index: number;
      version?: 'original' | 'cleaned';
    }
  ) =>
    request<ExplanationResponse>(`/api/datasets/${encodeURIComponent(datasetId)}/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  cleanDataset: (
    datasetId: string,
    payload: {
      operation_type: string;
      column_name?: string | null;
      params: Record<string, any>;
      preview_only: boolean;
    }
  ) =>
    request<any>(`/api/datasets/${encodeURIComponent(datasetId)}/clean`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  undoCleaning: (datasetId: string) =>
    request<{ undone_step: number; current_version: string; remaining_steps: number }>(
      `/api/datasets/${encodeURIComponent(datasetId)}/clean/undo`,
      { method: 'POST' }
    ),

  getCleaningHistory: (datasetId: string) =>
    request<{ history: CleaningHistoryItem[] }>(`/api/datasets/${encodeURIComponent(datasetId)}/history`),

  getComparison: (datasetId: string, targetColumn?: string) => {
    const qs = targetColumn ? `?target_column=${encodeURIComponent(targetColumn)}` : '';
    return request<ComparisonResponse>(`/api/datasets/${encodeURIComponent(datasetId)}/comparison${qs}`);
  },

  getSettings: () => request<WorkspaceSettings>('/api/settings'),

  updateSettings: (payload: Partial<WorkspaceSettings>) =>
    request<WorkspaceSettings>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};

export function triggerFileDownload(url: string, fallbackName?: string): void {
  const link = document.createElement('a');
  link.href = url;
  if (fallbackName) link.download = fallbackName;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}
