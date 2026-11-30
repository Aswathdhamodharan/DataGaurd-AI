import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Play, ShieldAlert, BrainCircuit, ArrowUpRight, Sparkles } from 'lucide-react';
import type { ComparisonResponse, DatasetDetailPayload, NavSection } from '../types/dataguard';

interface OverviewPageProps {
  detail: DatasetDetailPayload | null;
  comparison: ComparisonResponse | null;
  activeVersion: 'original' | 'cleaned';
  onNavigate: (sec: NavSection) => void;
  onQuickAnomaly: () => void;
  onQuickTrain: () => void;
  busy: boolean;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  detail,
  comparison,
  activeVersion,
  onNavigate,
  onQuickAnomaly,
  onQuickTrain,
  busy,
}) => {
  if (!detail) {
    return (
      <div className="p-10 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-center space-y-4">
        <h2 className="font-display text-lg font-semibold">No dataset selected</h2>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Upload a CSV/Excel file or load a sample dataset from Dataset Management to view analytics.
        </p>
        <button
          onClick={() => onNavigate('datasets')}
          className="px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 text-white hover:bg-blue-700"
        >
          Go to Dataset Management
        </button>
      </div>
    );
  }

  const { dataset, profile, quality, anomaly, latest_ml_run } = detail;
  const ov = profile?.overview;
  const scores = quality?.scores;

  const bestModel = latest_ml_run?.models.find((m) => m.is_best) || latest_ml_run?.models[0];
  const primaryMetricLabel =
    latest_ml_run?.task_type === 'regression'
      ? `R² ${bestModel?.metrics?.r2 ?? '—'}`
      : bestModel
        ? `F1 ${((bestModel.metrics?.f1_score ?? 0) * 100).toFixed(1)}%`
        : 'Not Trained';

  const riskDistData = latest_ml_run?.risk_distribution
    ? Object.entries(latest_ml_run.risk_distribution).map(([name, value]) => ({ name, value }))
    : [];

  const qualityDimData =
    quality?.formula_breakdown?.dimensions.map((d) => ({
      name: d.name,
      score: d.score,
    })) || [];

  const missingData = (profile?.missing_by_column || [])
    .filter((m) => m.missing_count > 0)
    .slice(0, 8);

  const featureImpData = (bestModel?.feature_importance || []).slice(0, 8);

  const beforeAfterData = comparison
    ? [
        {
          metric: 'Overall',
          Before: comparison.quality_comparison.before.overall_score,
          After: comparison.quality_comparison.after.overall_score,
        },
        {
          metric: 'Completeness',
          Before: comparison.quality_comparison.before.completeness_score,
          After: comparison.quality_comparison.after.completeness_score,
        },
        {
          metric: 'Uniqueness',
          Before: comparison.quality_comparison.before.uniqueness_score,
          After: comparison.quality_comparison.after.uniqueness_score,
        },
        {
          metric: 'Validity',
          Before: comparison.quality_comparison.before.validity_score,
          After: comparison.quality_comparison.after.validity_score,
        },
        {
          metric: 'Consistency',
          Before: comparison.quality_comparison.before.consistency_score,
          After: comparison.quality_comparison.after.consistency_score,
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900 dark:text-white">{dataset.name}</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Version: {activeVersion === 'cleaned' ? 'Cleaned Working Copy' : 'Original Immutable Copy'} · File: {dataset.original_filename}
            {dataset.is_synthetic ? ' · Synthetic Benchmark Dataset' : ''}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {!anomaly && (
            <button
              onClick={onQuickAnomaly}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            >
              <ShieldAlert className="w-3.5 h-3.5 text-amber-500" />
              <span>Run Anomaly Scan</span>
            </button>
          )}
          {!latest_ml_run && dataset.recommended_target && (
            <button
              onClick={onQuickTrain}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white transition-colors"
            >
              <BrainCircuit className="w-3.5 h-3.5" />
              <span>Train Risk Model ({dataset.recommended_target})</span>
            </button>
          )}
        </div>
      </div>

      {/* 8 KPI Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">Total Records</div>
          <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-slate-900 dark:text-white">
            {(ov?.total_rows ?? dataset.row_count).toLocaleString()}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            {(ov?.total_columns ?? dataset.col_count)} columns
          </div>
        </div>

        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">Data Quality Score</div>
          <div
            className={`font-mono tabular-nums text-2xl font-bold mt-1 ${
              (scores?.overall_score ?? 0) >= 85
                ? 'text-emerald-600 dark:text-emerald-400'
                : (scores?.overall_score ?? 0) >= 65
                  ? 'text-amber-600 dark:text-amber-400'
                  : 'text-rose-600 dark:text-rose-400'
            }`}
          >
            {scores ? `${scores.overall_score.toFixed(1)} / 100` : '—'}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            {quality ? `${quality.total_issues} active issues` : 'Pending check'}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">Missing Values</div>
          <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-slate-900 dark:text-white">
            {(ov?.missing_cells ?? 0).toLocaleString()}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            {ov ? `${ov.missing_pct}% of cells` : 'Run profiling'}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">Duplicate Records</div>
          <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-slate-900 dark:text-white">
            {(ov?.duplicate_rows ?? 0).toLocaleString()}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            {ov ? `${ov.duplicate_pct}% of rows` : 'Run profiling'}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">Anomalies Detected</div>
          <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-amber-600 dark:text-amber-400">
            {anomaly ? anomaly.anomaly_count.toLocaleString() : '—'}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            {anomaly ? `${anomaly.anomaly_percentage}% (${anomaly.algorithm})` : 'Not run yet'}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">Model Performance</div>
          <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-blue-600 dark:text-blue-400">
            {primaryMetricLabel}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 truncate">
            {bestModel ? bestModel.model_name : 'No model trained'}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">Predicted High Risk</div>
          <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-slate-900 dark:text-white">
            {riskDistData.length > 0 ? riskDistData[riskDistData.length - 1].value.toLocaleString() : '—'}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1 truncate">
            {riskDistData.length > 0 ? riskDistData[riskDistData.length - 1].name : 'Train model to view'}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">Schema Composition</div>
          <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-slate-900 dark:text-white">
            {ov ? `${ov.numerical_count}N / ${ov.categorical_count}C` : '—'}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            {ov ? `${ov.datetime_count} dates · ${ov.identifier_count} IDs` : 'Pending profile'}
          </div>
        </div>
      </div>

      {/* Charts Grid */}
      <div className="grid lg:grid-cols-2 gap-6">
        {/* Quality Score Breakdown */}
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                Data Quality Dimensions
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Weighted assessment (0–100 scale)
              </p>
            </div>
            <button
              onClick={() => onNavigate('quality')}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 inline-flex items-center gap-1 hover:underline"
            >
              Inspect Rules <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="h-64">
            {qualityDimData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={qualityDimData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#94a3b8' }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#94a3b8' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="score" radius={[4, 4, 0, 0]}>
                    {qualityDimData.map((entry, idx) => (
                      <Cell
                        key={idx}
                        fill={entry.score >= 85 ? '#10b981' : entry.score >= 65 ? '#f59e0b' : '#ef4444'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                Quality scores not available yet.
              </div>
            )}
          </div>
        </div>

        {/* Missing Values by Column */}
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                Missing Values by Column
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Top columns containing null cells
              </p>
            </div>
            <button
              onClick={() => onNavigate('cleaning')}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 inline-flex items-center gap-1 hover:underline"
            >
              Clean Data <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="h-64">
            {missingData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={missingData} layout="vertical" margin={{ top: 5, right: 20, left: 20, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <YAxis dataKey="column" type="category" width={110} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="missing_count" fill="#f59e0b" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-emerald-600 dark:text-emerald-400">
                Zero missing values across all columns.
              </div>
            )}
          </div>
        </div>

        {/* Anomaly Score Distribution */}
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                Anomaly Score Distribution
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Normal vs. unusual records across normalized score bins
              </p>
            </div>
            <button
              onClick={() => onNavigate('anomalies')}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 inline-flex items-center gap-1 hover:underline"
            >
              View Anomalies <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="h-64">
            {anomaly ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={anomaly.score_histogram} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="range" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="normal_count" name="Normal" stackId="a" fill="#3b82f6" />
                  <Bar dataKey="anomaly_count" name="Anomaly" stackId="a" fill="#ef4444" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex flex-col items-center justify-center gap-3 text-xs text-slate-500">
                <span>Run Isolation Forest or LOF to inspect score distribution.</span>
                <button
                  onClick={onQuickAnomaly}
                  disabled={busy}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 dark:bg-slate-800 text-white text-xs font-medium"
                >
                  <Play className="w-3 h-3" /> Run Isolation Forest
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Feature Importance / Risk Prediction */}
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                {featureImpData.length > 0 ? `Top Feature Importance (${bestModel?.model_name})` : 'Supervised Risk Modeling'}
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {latest_ml_run ? `Target: ${latest_ml_run.target_column}` : 'Select a target column to train risk predictors'}
              </p>
            </div>
            <button
              onClick={() => onNavigate('prediction')}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 inline-flex items-center gap-1 hover:underline"
            >
              Modeling Studio <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="h-64">
            {featureImpData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={featureImpData} layout="vertical" margin={{ top: 5, right: 20, left: 20, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <YAxis dataKey="feature" type="category" width={120} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="importance" fill="#2563eb" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex flex-col items-center justify-center gap-3 text-xs text-slate-500">
                <span>No supervised model trained on this dataset yet.</span>
                <button
                  onClick={() => onNavigate('prediction')}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600 text-white text-xs font-medium"
                >
                  <Sparkles className="w-3 h-3" /> Configure Target & Train
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Before / After Preview if cleaned exists */}
      {comparison && dataset.has_cleaned && (
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                Before & After Cleaning Quality Impact
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">{comparison.analytical_summary}</p>
            </div>
            <button
              onClick={() => onNavigate('evaluation')}
              className="text-xs font-medium text-blue-600 dark:text-blue-400 inline-flex items-center gap-1 hover:underline"
            >
              Full Experiment <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={beforeAfterData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                <XAxis dataKey="metric" tick={{ fontSize: 12, fill: '#94a3b8' }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#94a3b8' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="Before" fill="#64748b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="After" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
};
