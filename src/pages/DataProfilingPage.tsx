import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RefreshCw } from 'lucide-react';
import type { DatasetProfile } from '../types/dataguard';

interface DataProfilingPageProps {
  profile: DatasetProfile | null;
  onRefreshProfile: () => void;
  busy: boolean;
}

export const DataProfilingPage: React.FC<DataProfilingPageProps> = ({
  profile,
  onRefreshProfile,
  busy,
}) => {
  const [selectedNumCol, setSelectedNumCol] = useState<string>('');
  const [selectedCatCol, setSelectedCatCol] = useState<string>('');

  if (!profile) {
    return (
      <div className="p-8 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-center space-y-3">
        <p className="text-sm text-slate-500">No dataset profile generated yet.</p>
        <button
          onClick={onRefreshProfile}
          disabled={busy}
          className="px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 text-white"
        >
          Generate Profile
        </button>
      </div>
    );
  }

  const numDists = profile.numerical_distributions || [];
  const catDists = profile.categorical_distributions || [];
  const activeNumDist = numDists.find((d) => d.column === selectedNumCol) || numDists[0];
  const activeCatDist = catDists.find((d) => d.column === selectedCatCol) || catDists[0];
  const corr = profile.correlation_matrix;

  const getCorrBg = (val: number) => {
    const abs = Math.min(Math.abs(val), 1);
    if (val >= 0) return `rgba(37, 99, 235, ${(0.12 + abs * 0.72).toFixed(2)})`;
    return `rgba(225, 29, 72, ${(0.12 + abs * 0.72).toFixed(2)})`;
  };

  return (
    <div className="space-y-6">
      {/* Summary Header */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1.5">
          <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">Automated Dataset Profile</h1>
          <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">{profile.summary_text}</p>
        </div>
        <button
          onClick={onRefreshProfile}
          disabled={busy}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-slate-900 dark:bg-slate-800 text-white hover:bg-slate-800 dark:hover:bg-slate-700 shrink-0"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} />
          <span>Recompute Profile</span>
        </button>
      </div>

      {/* Distributions */}
      <div className="grid lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Numerical Feature Distribution
            </h2>
            {numDists.length > 0 && (
              <select
                value={activeNumDist?.column || ''}
                onChange={(e) => setSelectedNumCol(e.target.value)}
                className="px-2.5 py-1 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                {numDists.map((d) => (
                  <option key={d.column} value={d.column}>
                    {d.column}
                  </option>
                ))}
              </select>
            )}
          </div>
          <div className="h-64">
            {activeNumDist ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={activeNumDist.bins}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="bin" tick={{ fontSize: 10, fill: '#94a3b8' }} />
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
                  <Bar dataKey="count" fill="#2563eb" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                No numerical distributions available.
              </div>
            )}
          </div>
        </div>

        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Categorical Feature Distribution
            </h2>
            {catDists.length > 0 && (
              <select
                value={activeCatDist?.column || ''}
                onChange={(e) => setSelectedCatCol(e.target.value)}
                className="px-2.5 py-1 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                {catDists.map((d) => (
                  <option key={d.column} value={d.column}>
                    {d.column}
                  </option>
                ))}
              </select>
            )}
          </div>
          <div className="h-64">
            {activeCatDist ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={activeCatDist.categories} layout="vertical" margin={{ left: 20, right: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <YAxis dataKey="label" type="category" width={110} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" fill="#10b981" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                No categorical distributions available.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Correlation Heatmap */}
      {corr && corr.columns.length >= 2 && (
        <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div>
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Pearson Correlation Heatmap
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Linear correlation between numerical features (-1.0 inverse in crimson to +1.0 positive in cobalt)
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="text-[11px] font-mono tabular-nums border-collapse">
              <thead>
                <tr>
                  <th className="p-2 text-left text-slate-500" />
                  {corr.columns.map((c) => (
                    <th key={c} className="p-2 text-center font-medium text-slate-600 dark:text-slate-300 max-w-[90px] truncate">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {corr.columns.map((rowCol, i) => (
                  <tr key={rowCol}>
                    <td className="p-2 font-medium text-slate-700 dark:text-slate-200 whitespace-nowrap">{rowCol}</td>
                    {corr.matrix[i].map((val, j) => (
                      <td
                        key={j}
                        style={{ backgroundColor: getCorrBg(val) }}
                        className="p-2 text-center border border-slate-200/40 dark:border-slate-800/60 text-slate-900 dark:text-white min-w-[54px]"
                      >
                        {val.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Column-Level Statistics */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
        <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">Column-Level Statistics</h2>
        <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
              <tr>
                <th className="px-3 py-2.5">Column</th>
                <th className="px-3 py-2.5">Role / Dtype</th>
                <th className="px-3 py-2.5 text-right">Missing</th>
                <th className="px-3 py-2.5 text-right">Unique</th>
                <th className="px-3 py-2.5 text-right">Mean</th>
                <th className="px-3 py-2.5 text-right">Median</th>
                <th className="px-3 py-2.5 text-right">Std</th>
                <th className="px-3 py-2.5 text-right">Min</th>
                <th className="px-3 py-2.5 text-right">Q25 / Q75</th>
                <th className="px-3 py-2.5 text-right">Max</th>
                <th className="px-3 py-2.5">Mode</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800 font-mono tabular-nums">
              {profile.column_stats.map((col) => (
                <tr key={col.column} className="hover:bg-slate-50 dark:hover:bg-slate-800/40 h-9">
                  <td className="px-3 py-2 font-sans font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                    {col.column}
                  </td>
                  <td className="px-3 py-2 text-slate-500 dark:text-slate-400 whitespace-nowrap">
                    {col.inferred_role} · {col.dtype}
                  </td>
                  <td className="px-3 py-2 text-right">
                    {col.missing_count} ({col.missing_pct}%)
                  </td>
                  <td className="px-3 py-2 text-right">{col.unique_count}</td>
                  <td className="px-3 py-2 text-right">{col.mean !== null ? col.mean.toFixed(2) : '—'}</td>
                  <td className="px-3 py-2 text-right">{col.median !== null ? col.median.toFixed(2) : '—'}</td>
                  <td className="px-3 py-2 text-right">{col.std !== null ? col.std.toFixed(2) : '—'}</td>
                  <td className="px-3 py-2 text-right">{col.min !== null ? col.min.toFixed(2) : '—'}</td>
                  <td className="px-3 py-2 text-right whitespace-nowrap">
                    {col.q25 !== null && col.q75 !== null ? `${col.q25.toFixed(1)} / ${col.q75.toFixed(1)}` : '—'}
                  </td>
                  <td className="px-3 py-2 text-right">{col.max !== null ? col.max.toFixed(2) : '—'}</td>
                  <td className="px-3 py-2 max-w-[140px] truncate">{col.mode !== null ? String(col.mode) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
