import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, Info, Play, Sparkles } from 'lucide-react';
import { triggerFileDownload } from '../services/api';
import type { AnomalyResult } from '../types/dataguard';

interface AnomalyDetectionPageProps {
  datasetId: string;
  anomaly: AnomalyResult | null;
  columns: string[];
  defaultContamination: number;
  onRunAnomaly: (params: {
    algorithm: 'isolation_forest' | 'lof';
    contamination: number;
    feature_columns?: string[];
  }) => void;
  onExplainRow: (rowIndex: number) => void;
  hasTrainedModel: boolean;
  busy: boolean;
}

export const AnomalyDetectionPage: React.FC<AnomalyDetectionPageProps> = ({
  datasetId,
  anomaly,
  columns,
  defaultContamination,
  onRunAnomaly,
  onExplainRow,
  hasTrainedModel,
  busy,
}) => {
  const [algorithm, setAlgorithm] = useState<'isolation_forest' | 'lof'>('isolation_forest');
  const [contamination, setContamination] = useState<number>(defaultContamination || 0.05);
  const [selectedCols, setSelectedCols] = useState<string[]>([]);

  const toggleCol = (col: string) => {
    setSelectedCols((prev) => (prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]));
  };

  return (
    <div className="space-y-6">
      {/* Configuration Panel */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">
              Unsupervised ML Anomaly Detection
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Scikit-learn preprocessing pipeline + Isolation Forest or Local Outlier Factor (LOF)
            </p>
          </div>
          <button
            onClick={() =>
              onRunAnomaly({
                algorithm,
                contamination,
                feature_columns: selectedCols.length > 0 ? selectedCols : undefined,
              })
            }
            disabled={busy}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white shrink-0"
          >
            <Play className="w-3.5 h-3.5" />
            <span>{busy ? 'Scoring Records...' : 'Run Anomaly Detection'}</span>
          </button>
        </div>

        <div className="grid md:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1.5">Algorithm</label>
            <select
              value={algorithm}
              onChange={(e) => setAlgorithm(e.target.value as 'isolation_forest' | 'lof')}
              className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              <option value="isolation_forest">Isolation Forest (Primary)</option>
              <option value="lof">Local Outlier Factor (Density Comparison)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1.5">
              Contamination Rate: <span className="font-mono font-semibold">{(contamination * 100).toFixed(1)}%</span>
            </label>
            <input
              type="range"
              min={0.01}
              max={0.25}
              step={0.01}
              value={contamination}
              onChange={(e) => setContamination(Number(e.target.value))}
              className="w-full accent-blue-600 mt-2"
            />
          </div>

          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1.5">
              Features ({selectedCols.length === 0 ? 'Auto-Selected Numerical & Categorical' : `${selectedCols.length} selected`})
            </label>
            <div className="max-h-20 overflow-y-auto flex flex-wrap gap-1.5 p-2 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              {columns.map((c) => (
                <button
                  type="button"
                  key={c}
                  onClick={() => toggleCol(c)}
                  className={`px-2 py-0.5 text-[11px] rounded border transition-colors ${
                    selectedCols.includes(c)
                      ? 'bg-blue-600 text-white border-blue-600'
                      : 'border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {c}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="flex items-start gap-2.5 p-3.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-300">
          <Info className="w-4 h-4 text-blue-500 shrink-0 mt-0.5" />
          <span>
            {anomaly?.disclaimer ||
              'An anomaly indicates an observation that differs significantly from the majority feature distribution. It does not automatically mean fraud, invalid data, or a confirmed business risk—flagged records warrant analyst review.'}
          </span>
        </div>
      </div>

      {/* Results */}
      {anomaly && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
              <div className="text-xs text-slate-500">Records Analyzed</div>
              <div className="font-mono tabular-nums text-2xl font-bold mt-1">{anomaly.total_analyzed.toLocaleString()}</div>
            </div>
            <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
              <div className="text-xs text-slate-500">Anomalies Flagged</div>
              <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-amber-600 dark:text-amber-400">
                {anomaly.anomaly_count.toLocaleString()}
              </div>
            </div>
            <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
              <div className="text-xs text-slate-500">Unusual Share</div>
              <div className="font-mono tabular-nums text-2xl font-bold mt-1">{anomaly.anomaly_percentage}%</div>
            </div>
            <div className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
              <div className="text-xs text-slate-500">Normal Records</div>
              <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-emerald-600 dark:text-emerald-400">
                {anomaly.normal_count.toLocaleString()}
              </div>
            </div>
          </div>

          <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Anomaly Score Distribution ({anomaly.algorithm === 'lof' ? 'Local Outlier Factor' : 'Isolation Forest'})
            </h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={anomaly.score_histogram}>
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
                  <Bar dataKey="anomaly_count" name="Flagged Anomaly" stackId="a" fill="#ef4444" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
            <div className="flex items-center justify-between gap-4">
              <div>
                <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                  Top Ranked Suspicious Records ({anomaly.top_anomalies.length})
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Ordered by normalized anomaly score with z-score feature deviations
                </p>
              </div>
              <button
                onClick={() => triggerFileDownload(`/api/datasets/${datasetId}/anomalies/download`)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <Download className="w-3.5 h-3.5" /> Download Flagged CSV
              </button>
            </div>

            <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
                  <tr>
                    <th className="px-3 py-2.5">Row #</th>
                    <th className="px-3 py-2.5 text-right">Score (0–100)</th>
                    <th className="px-3 py-2.5">Contributing Feature Deviations</th>
                    <th className="px-3 py-2.5">Record Snapshot</th>
                    {hasTrainedModel && <th className="px-3 py-2.5 text-right">Explain</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {anomaly.top_anomalies.map((item) => (
                    <tr key={item.row_index} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                      <td className="px-3 py-2.5 font-mono tabular-nums font-medium">{item.row_index}</td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums font-semibold text-rose-600 dark:text-rose-400">
                        {item.anomaly_score.toFixed(1)}
                      </td>
                      <td className="px-3 py-2.5 min-w-[240px]">
                        <div className="space-y-0.5 font-mono text-[11px]">
                          {item.contributing_columns.map((cc) => (
                            <div key={cc.column}>
                              <span className="text-slate-700 dark:text-slate-200">{cc.column}</span>={String(cc.value)}{' '}
                              <span className="text-amber-600 dark:text-amber-400">({cc.z_score > 0 ? `+${cc.z_score}` : cc.z_score}σ)</span>
                            </div>
                          ))}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-slate-500 dark:text-slate-400 max-w-[360px] truncate">
                        {Object.entries(item.record)
                          .slice(0, 5)
                          .map(([k, v]) => `${k}=${v}`)
                          .join(' · ')}
                      </td>
                      {hasTrainedModel && (
                        <td className="px-3 py-2.5 text-right">
                          <button
                            onClick={() => onExplainRow(item.row_index)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium rounded border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
                          >
                            <Sparkles className="w-3 h-3 text-blue-500" /> SHAP
                          </button>
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
