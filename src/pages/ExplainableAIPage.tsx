import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Info, Search } from 'lucide-react';
import { api } from '../services/api';
import type { ExplanationResponse, MLTrainingRun } from '../types/dataguard';

interface ExplainableAIPageProps {
  datasetId: string;
  latestRun: MLTrainingRun | null;
  activeVersion: 'original' | 'cleaned';
  initialRowIndex: number;
  totalRows: number;
}

export const ExplainableAIPage: React.FC<ExplainableAIPageProps> = ({
  datasetId,
  latestRun,
  activeVersion,
  initialRowIndex,
  totalRows,
}) => {
  const [rowIdx, setRowIdx] = useState<number>(initialRowIndex);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [explanation, setExplanation] = useState<ExplanationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setRowIdx(initialRowIndex);
  }, [initialRowIndex]);

  const fetchExplanation = async (idx: number, modelName?: string) => {
    if (!latestRun) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.explainRecord(datasetId, {
        training_run_id: latestRun.training_run_id,
        model_name: modelName || selectedModel || undefined,
        row_index: idx,
        version: activeVersion,
      });
      setExplanation(res);
    } catch (err: any) {
      setError(err?.message || 'Unable to explain record.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (latestRun) {
      fetchExplanation(rowIdx, selectedModel || latestRun.best_model_name);
    } else {
      setExplanation(null);
    }
  }, [datasetId, latestRun?.training_run_id, activeVersion]);

  if (!latestRun) {
    return (
      <div className="p-8 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-center space-y-2">
        <h2 className="font-display text-base font-semibold">No Trained Model Available</h2>
        <p className="text-xs text-slate-500">
          Train a supervised model in the Risk Prediction module first to generate global and local SHAP explanations.
        </p>
      </div>
    );
  }

  const bestModel = latestRun.models.find((m) => m.is_best) || latestRun.models[0];
  const globalItems =
    bestModel?.shap_summary?.global_importance ||
    bestModel?.feature_importance.map((f) => ({
      feature: f.feature,
      mean_abs_shap: f.importance,
      normalized_importance: f.importance,
    })) ||
    [];

  return (
    <div className="space-y-6">
      {/* Global Feature Importance */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">
              Explainable AI ({bestModel?.shap_summary?.method || 'SHAP'})
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Global feature contributions for {latestRun.best_model_name} predicting '{latestRun.target_column}'
            </p>
          </div>
        </div>

        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={globalItems.slice(0, 10)} layout="vertical" margin={{ left: 24, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
              <XAxis type="number" tick={{ fontSize: 11, fill: '#94a3b8' }} />
              <YAxis dataKey="feature" type="category" width={130} tick={{ fontSize: 11, fill: '#94a3b8' }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  color: '#f8fafc',
                  fontSize: '12px',
                }}
              />
              <Bar dataKey="mean_abs_shap" name="Mean |SHAP| Impact" fill="#2563eb" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Local Record Explanation */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Local Record Prediction Explanation
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Inspect positive and negative feature contributions for any individual row (0 to {Math.max(0, totalRows - 1)})
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedModel || latestRun.best_model_name}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="px-2.5 py-1.5 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              {latestRun.models.map((m) => (
                <option key={m.model_name} value={m.model_name}>
                  {m.model_name}
                </option>
              ))}
            </select>

            <input
              type="number"
              min={0}
              max={Math.max(0, totalRows - 1)}
              value={rowIdx}
              onChange={(e) => setRowIdx(Math.max(0, Number(e.target.value)))}
              className="w-24 px-2.5 py-1.5 text-xs font-mono rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            />

            <button
              onClick={() => fetchExplanation(rowIdx, selectedModel || latestRun.best_model_name)}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-blue-600 text-white hover:bg-blue-700"
            >
              <Search className="w-3.5 h-3.5" />
              <span>{loading ? 'Computing...' : 'Explain Record'}</span>
            </button>
          </div>
        </div>

        {error && <div className="text-xs text-rose-500">{error}</div>}

        {explanation && (
          <div className="space-y-5">
            <div className="p-4 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 space-y-2">
              <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
                <span>Row #{explanation.row_index}</span>
                <span>·</span>
                <span>Method: {explanation.method_used}</span>
                <span>·</span>
                <span>
                  Prediction: <strong className="text-slate-900 dark:text-white">{String(explanation.predicted_outcome)}</strong>
                </span>
                {explanation.risk_probability !== null && (
                  <>
                    <span>·</span>
                    <span className="text-blue-600 dark:text-blue-400">
                      Risk Probability: {(explanation.risk_probability * 100).toFixed(1)}%
                    </span>
                  </>
                )}
              </div>
              <p className="text-sm text-slate-700 dark:text-slate-200 leading-relaxed">
                {explanation.narrative_explanation}
              </p>
            </div>

            <div className="grid lg:grid-cols-12 gap-6">
              <div className="lg:col-span-7 h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={explanation.contributions.slice(0, 10)}
                    layout="vertical"
                    margin={{ left: 24, right: 24 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                    <XAxis type="number" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                    <YAxis dataKey="feature" type="category" width={125} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                    <ReferenceLine x={0} stroke="#64748b" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        borderRadius: '8px',
                        color: '#f8fafc',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="contribution" name="Feature Contribution" radius={[4, 4, 4, 4]}>
                      {explanation.contributions.slice(0, 10).map((entry, idx) => (
                        <Cell key={idx} fill={entry.contribution >= 0 ? '#ef4444' : '#10b981'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="lg:col-span-5 overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg max-h-72">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 sticky top-0">
                    <tr>
                      <th className="px-3 py-2">Feature</th>
                      <th className="px-3 py-2">Value</th>
                      <th className="px-3 py-2 text-right">SHAP</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800 font-mono tabular-nums">
                    {explanation.contributions.map((c) => (
                      <tr key={c.feature} className="h-8">
                        <td className="px-3 py-1.5 font-sans font-medium">{c.feature}</td>
                        <td className="px-3 py-1.5 text-slate-500 max-w-[100px] truncate">{String(c.feature_value)}</td>
                        <td
                          className={`px-3 py-1.5 text-right font-semibold ${
                            c.contribution >= 0 ? 'text-rose-600 dark:text-rose-400' : 'text-emerald-600 dark:text-emerald-400'
                          }`}
                        >
                          {c.contribution >= 0 ? `+${c.contribution.toFixed(4)}` : c.contribution.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="flex items-start gap-2.5 p-3.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-300">
              <Info className="w-4 h-4 text-blue-500 shrink-0 mt-0.5" />
              <span>{explanation.epistemic_note}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
