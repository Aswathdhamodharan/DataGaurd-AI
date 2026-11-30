import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GitCompare, RefreshCw } from 'lucide-react';
import { api } from '../services/api';
import type { ComparisonResponse, MLTrainingRun } from '../types/dataguard';

interface ModelEvaluationPageProps {
  datasetId: string;
  latestRun: MLTrainingRun | null;
  hasCleaned: boolean;
  columns: string[];
  recommendedTarget: string | null;
}

export const ModelEvaluationPage: React.FC<ModelEvaluationPageProps> = ({
  datasetId,
  latestRun,
  hasCleaned,
  columns,
  recommendedTarget,
}) => {
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [compTarget, setCompTarget] = useState<string>(latestRun?.target_column || recommendedTarget || '');
  const [loadingComp, setLoadingComp] = useState(false);

  const fetchComparison = async (target?: string) => {
    setLoadingComp(true);
    try {
      const res = await api.getComparison(datasetId, target || compTarget || undefined);
      setComparison(res);
    } catch {
      setComparison(null);
    } finally {
      setLoadingComp(false);
    }
  };

  useEffect(() => {
    setCompTarget(latestRun?.target_column || recommendedTarget || '');
    fetchComparison(latestRun?.target_column || recommendedTarget || undefined);
  }, [datasetId, hasCleaned, latestRun?.training_run_id]);

  const bestModel = latestRun?.models.find((m) => m.is_best) || latestRun?.models[0];
  const cm: number[][] | undefined = bestModel?.metrics?.confusion_matrix;
  const classLabels: string[] = bestModel?.metrics?.class_labels || [];
  const rocCurve: Array<{ fpr: number; tpr: number }> = bestModel?.metrics?.roc_curve || [];

  const qualityChartData = comparison
    ? [
        {
          dim: 'Overall',
          Before: comparison.quality_comparison.before.overall_score,
          After: comparison.quality_comparison.after.overall_score,
        },
        {
          dim: 'Completeness',
          Before: comparison.quality_comparison.before.completeness_score,
          After: comparison.quality_comparison.after.completeness_score,
        },
        {
          dim: 'Uniqueness',
          Before: comparison.quality_comparison.before.uniqueness_score,
          After: comparison.quality_comparison.after.uniqueness_score,
        },
        {
          dim: 'Validity',
          Before: comparison.quality_comparison.before.validity_score,
          After: comparison.quality_comparison.after.validity_score,
        },
        {
          dim: 'Consistency',
          Before: comparison.quality_comparison.before.consistency_score,
          After: comparison.quality_comparison.after.consistency_score,
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      {/* Model Evaluation Metrics */}
      {latestRun ? (
        <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5">
          <div>
            <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">
              Model Evaluation & Comparison
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 font-mono">
              Target: {latestRun.target_column} · Task: {latestRun.task_type} · Selection Metric: {latestRun.selection_metric} · Best:{' '}
              {latestRun.best_model_name}
            </p>
          </div>

          <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800">
                <tr>
                  <th className="px-3 py-2.5">Algorithm</th>
                  <th className="px-3 py-2.5">Selected</th>
                  {latestRun.task_type === 'regression' ? (
                    <>
                      <th className="px-3 py-2.5 text-right">R²</th>
                      <th className="px-3 py-2.5 text-right">RMSE</th>
                      <th className="px-3 py-2.5 text-right">MAE</th>
                      <th className="px-3 py-2.5 text-right">MSE</th>
                    </>
                  ) : (
                    <>
                      <th className="px-3 py-2.5 text-right">Accuracy</th>
                      <th className="px-3 py-2.5 text-right">Precision</th>
                      <th className="px-3 py-2.5 text-right">Recall</th>
                      <th className="px-3 py-2.5 text-right">F1-Score</th>
                      <th className="px-3 py-2.5 text-right">ROC-AUC</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800 font-mono tabular-nums">
                {latestRun.models.map((m) => (
                  <tr
                    key={m.model_name}
                    className={m.is_best ? 'bg-blue-50/60 dark:bg-blue-950/20 font-semibold' : ''}
                  >
                    <td className="px-3 py-2.5 font-sans">{m.model_name}</td>
                    <td className="px-3 py-2.5">{m.is_best ? 'Best Model' : '—'}</td>
                    {latestRun.task_type === 'regression' ? (
                      <>
                        <td className="px-3 py-2.5 text-right">{m.metrics.r2}</td>
                        <td className="px-3 py-2.5 text-right">{m.metrics.rmse}</td>
                        <td className="px-3 py-2.5 text-right">{m.metrics.mae}</td>
                        <td className="px-3 py-2.5 text-right">{m.metrics.mse}</td>
                      </>
                    ) : (
                      <>
                        <td className="px-3 py-2.5 text-right">{(m.metrics.accuracy * 100).toFixed(2)}%</td>
                        <td className="px-3 py-2.5 text-right">{(m.metrics.precision * 100).toFixed(2)}%</td>
                        <td className="px-3 py-2.5 text-right">{(m.metrics.recall * 100).toFixed(2)}%</td>
                        <td className="px-3 py-2.5 text-right">{(m.metrics.f1_score * 100).toFixed(2)}%</td>
                        <td className="px-3 py-2.5 text-right">
                          {m.metrics.roc_auc !== undefined && m.metrics.roc_auc !== null
                            ? (m.metrics.roc_auc * 100).toFixed(2) + '%'
                            : '—'}
                        </td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Confusion Matrix & ROC Curve */}
          {(cm || rocCurve.length > 0) && (
            <div className="grid lg:grid-cols-2 gap-6 pt-2">
              {cm && (
                <div className="space-y-3">
                  <h3 className="font-display text-sm font-semibold">
                    Confusion Matrix ({bestModel?.model_name})
                  </h3>
                  <div className="overflow-x-auto">
                    <table className="text-xs font-mono tabular-nums border-collapse">
                      <thead>
                        <tr>
                          <th className="p-2 text-slate-500 text-left">Actual \ Pred</th>
                          {classLabels.map((lbl) => (
                            <th key={lbl} className="p-2 text-center border border-slate-200 dark:border-slate-800">
                              Pred {lbl}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {cm.map((row, rIdx) => (
                          <tr key={rIdx}>
                            <td className="p-2 font-medium border border-slate-200 dark:border-slate-800">
                              Actual {classLabels[rIdx] ?? rIdx}
                            </td>
                            {row.map((val, cIdx) => (
                              <td
                                key={cIdx}
                                className={`p-3 text-center border border-slate-200 dark:border-slate-800 ${
                                  rIdx === cIdx
                                    ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 font-bold'
                                    : 'bg-slate-50 dark:bg-slate-950'
                                }`}
                              >
                                {val}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {rocCurve.length > 0 && (
                <div className="space-y-3">
                  <h3 className="font-display text-sm font-semibold">
                    ROC Curve (AUC = {bestModel?.metrics?.roc_auc})
                  </h3>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={rocCurve}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                        <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0f172a',
                            borderColor: '#334155',
                            borderRadius: '8px',
                            color: '#f8fafc',
                            fontSize: '12px',
                          }}
                        />
                        <Line type="monotone" dataKey="tpr" stroke="#2563eb" strokeWidth={2} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-xs text-slate-500">
          Train a supervised model in Risk Prediction to view full evaluation metrics, confusion matrix, and ROC curves.
        </div>
      )}

      {/* Controlled Before & After Cleaning Comparison */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-lg font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <GitCompare className="w-4 h-4 text-blue-500" />
              <span>Before & After Cleaning Comparison</span>
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Evaluates Original vs. Cleaned datasets using identical features, metrics, and aligned train/test split indices.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={compTarget}
              onChange={(e) => setCompTarget(e.target.value)}
              className="px-2.5 py-1.5 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              <option value="">Quality-Only Comparison</option>
              {columns.map((c) => (
                <option key={c} value={c}>
                  Target: {c}
                </option>
              ))}
            </select>
            <button
              onClick={() => fetchComparison(compTarget)}
              disabled={loadingComp}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-slate-900 dark:bg-blue-600 text-white"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingComp ? 'animate-spin' : ''}`} />
              <span>Run Experiment</span>
            </button>
          </div>
        </div>

        {comparison && (
          <div className="space-y-6">
            <div className="p-4 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-sm text-slate-700 dark:text-slate-200">
              {comparison.analytical_summary}
            </div>

            <div className="grid lg:grid-cols-2 gap-6">
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={qualityChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                    <XAxis dataKey="dim" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#94a3b8' }} />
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

              <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800">
                    <tr>
                      <th className="px-3 py-2.5">Quality Metric</th>
                      <th className="px-3 py-2.5 text-right">Before</th>
                      <th className="px-3 py-2.5 text-right">After</th>
                      <th className="px-3 py-2.5 text-right">Delta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800 font-mono tabular-nums">
                    {[
                      ['Overall Score', 'overall_score'],
                      ['Completeness', 'completeness_score'],
                      ['Uniqueness', 'uniqueness_score'],
                      ['Validity', 'validity_score'],
                      ['Consistency', 'consistency_score'],
                    ].map(([label, key]) => {
                      const d = comparison.quality_comparison.deltas[key] ?? 0;
                      return (
                        <tr key={key} className="h-9">
                          <td className="px-3 py-2 font-sans">{label}</td>
                          <td className="px-3 py-2 text-right">{comparison.quality_comparison.before[key]}</td>
                          <td className="px-3 py-2 text-right">{comparison.quality_comparison.after[key]}</td>
                          <td
                            className={`px-3 py-2 text-right font-semibold ${
                              d > 0 ? 'text-emerald-600 dark:text-emerald-400' : d < 0 ? 'text-rose-500' : 'text-slate-400'
                            }`}
                          >
                            {d > 0 ? `+${d}` : d}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {comparison.ml_comparison && (
              <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800">
                    <tr>
                      <th className="px-3 py-2.5">Model ({comparison.ml_comparison.selection_metric})</th>
                      <th className="px-3 py-2.5 text-right">Before Cleaning</th>
                      <th className="px-3 py-2.5 text-right">After Cleaning</th>
                      <th className="px-3 py-2.5 text-right">Delta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800 font-mono tabular-nums">
                    {comparison.ml_comparison.model_pairs.map((mp) => {
                      const km = comparison.ml_comparison!.selection_metric;
                      const b = mp.before_metrics[km];
                      const a = mp.after_metrics[km];
                      const d = mp.deltas[km] ?? 0;
                      return (
                        <tr key={mp.model_name} className="h-9">
                          <td className="px-3 py-2 font-sans font-medium">{mp.model_name}</td>
                          <td className="px-3 py-2 text-right">{b}</td>
                          <td className="px-3 py-2 text-right">{a}</td>
                          <td
                            className={`px-3 py-2 text-right font-semibold ${
                              d > 0 ? 'text-emerald-600 dark:text-emerald-400' : d < 0 ? 'text-rose-500' : 'text-slate-400'
                            }`}
                          >
                            {d > 0 ? `+${d}` : d}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
