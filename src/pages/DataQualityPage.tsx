import React, { useState } from 'react';
import { Plus, RefreshCw, Trash2 } from 'lucide-react';
import type { QualityResult, ValidationRule } from '../types/dataguard';

interface DataQualityPageProps {
  quality: QualityResult | null;
  rules: ValidationRule[];
  columns: string[];
  onRunCheck: () => void;
  onAddRule: (rule: {
    column_name: string;
    rule_type: ValidationRule['rule_type'];
    params: Record<string, any>;
    severity: ValidationRule['severity'];
    description?: string;
  }) => void;
  onDeleteRule: (ruleId: string) => void;
  busy: boolean;
}

export const DataQualityPage: React.FC<DataQualityPageProps> = ({
  quality,
  rules,
  columns,
  onRunCheck,
  onAddRule,
  onDeleteRule,
  busy,
}) => {
  const [sevFilter, setSevFilter] = useState<string>('ALL');
  const [newCol, setNewCol] = useState(columns[0] || '');
  const [newType, setNewType] = useState<ValidationRule['rule_type']>('non_negative');
  const [newSev, setNewSev] = useState<ValidationRule['severity']>('High');
  const [minVal, setMinVal] = useState('0');
  const [maxVal, setMaxVal] = useState('100');
  const [allowedVals, setAllowedVals] = useState('');
  const [regexPat, setRegexPat] = useState('');

  const handleCreateRule = (e: React.FormEvent) => {
    e.preventDefault();
    const col = newCol || columns[0];
    if (!col) return;
    let params: Record<string, any> = {};
    if (newType === 'range') {
      params = { min: minVal !== '' ? Number(minVal) : null, max: maxVal !== '' ? Number(maxVal) : null };
    } else if (newType === 'allowed_values') {
      params = {
        values: allowedVals
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
      };
    } else if (newType === 'regex_format') {
      params = { pattern: regexPat };
    }
    onAddRule({
      column_name: col,
      rule_type: newType,
      params,
      severity: newSev,
    });
  };

  const filteredIssues = (quality?.issues || []).filter(
    (iss) => sevFilter === 'ALL' || iss.severity === sevFilter
  );

  const sevColor = (sev: string) => {
    if (sev === 'Critical') return 'text-rose-600 dark:text-rose-400 font-semibold';
    if (sev === 'High') return 'text-amber-600 dark:text-amber-400 font-semibold';
    if (sev === 'Medium') return 'text-blue-600 dark:text-blue-400 font-medium';
    return 'text-slate-500 dark:text-slate-400';
  };

  return (
    <div className="space-y-6">
      {/* Score Card & Transparent Formula */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">
              Data Quality Score & Rule Engine
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400 font-mono mt-1">
              {quality?.formula_breakdown?.formula || 'Weighted quality index across 4 dimensions'}
            </p>
          </div>
          <button
            onClick={onRunCheck}
            disabled={busy}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} />
            <span>Re-run Quality Validation</span>
          </button>
        </div>

        {quality && (
          <div className="grid sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="p-4 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
              <div className="text-xs text-slate-500 dark:text-slate-400">Overall Score</div>
              <div className="font-mono tabular-nums text-3xl font-bold mt-1 text-slate-900 dark:text-white">
                {quality.scores.overall_score.toFixed(1)}
              </div>
              <div className="text-xs text-slate-500 mt-1">out of 100.0</div>
            </div>

            {quality.formula_breakdown.dimensions.map((dim) => (
              <div key={dim.name} className="p-4 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  {dim.name} ({Math.round(dim.weight * 100)}%)
                </div>
                <div className="font-mono tabular-nums text-2xl font-bold mt-1 text-slate-900 dark:text-white">
                  {dim.score.toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                  +{dim.weighted_contribution.toFixed(2)} pts · {dim.detail}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Recommendations & Problematic Columns */}
      {quality && (
        <div className="grid lg:grid-cols-2 gap-6">
          <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Quality Improvement Recommendations
            </h2>
            <ul className="space-y-2 text-sm text-slate-600 dark:text-slate-300">
              {quality.recommendations.map((rec, idx) => (
                <li key={idx} className="flex items-start gap-2">
                  <span className="font-mono text-xs text-blue-500 mt-0.5">{idx + 1}.</span>
                  <span>{rec}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Most Problematic Columns
            </h2>
            {quality.problematic_columns.length > 0 ? (
              <div className="divide-y divide-slate-200 dark:divide-slate-800 text-xs">
                {quality.problematic_columns.slice(0, 6).map((pc) => (
                  <div key={pc.column} className="py-2 flex items-center justify-between">
                    <span className="font-medium text-slate-800 dark:text-slate-200">{pc.column}</span>
                    <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      {pc.issue_count} issues · {pc.affected_records} records ·{' '}
                      <span className={sevColor(pc.max_severity)}>{pc.max_severity}</span>
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">No column-level issues detected.</p>
            )}
          </div>
        </div>
      )}

      {/* Detected Issues Table */}
      {quality && (
        <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                Detected Data Quality Issues ({filteredIssues.length})
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Note: Statistical outliers are flagged for review only and are never treated as automatically invalid without a violated business rule.
              </p>
            </div>
            <div className="flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-950 rounded-lg border border-slate-200 dark:border-slate-800">
              {['ALL', 'Critical', 'High', 'Medium', 'Low'].map((sev) => (
                <button
                  key={sev}
                  onClick={() => setSevFilter(sev)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors ${
                    sevFilter === sev
                      ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-sm'
                      : 'text-slate-500 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  {sev}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
                <tr>
                  <th className="px-3 py-2.5">ID</th>
                  <th className="px-3 py-2.5">Column</th>
                  <th className="px-3 py-2.5">Category</th>
                  <th className="px-3 py-2.5">Severity</th>
                  <th className="px-3 py-2.5 text-right">Affected</th>
                  <th className="px-3 py-2.5">Description</th>
                  <th className="px-3 py-2.5">Suggested Correction</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {filteredIssues.length > 0 ? (
                  filteredIssues.map((iss, idx) => (
                    <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                      <td className="px-3 py-2.5 font-mono whitespace-nowrap">{iss.issue_code}</td>
                      <td className="px-3 py-2.5 font-medium whitespace-nowrap">{iss.column_name}</td>
                      <td className="px-3 py-2.5 whitespace-nowrap">{iss.category}</td>
                      <td className={`px-3 py-2.5 whitespace-nowrap ${sevColor(iss.severity)}`}>{iss.severity}</td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">{iss.affected_count.toLocaleString()}</td>
                      <td className="px-3 py-2.5 min-w-[240px]">
                        <div>{iss.description}</div>
                        {iss.sample_row_ids.length > 0 && (
                          <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                            Sample rows: {iss.sample_row_ids.slice(0, 6).join(', ')}
                          </div>
                        )}
                      </td>
                      <td className="px-3 py-2.5 min-w-[200px] text-slate-600 dark:text-slate-300">
                        {iss.suggested_correction}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                      No quality issues in this severity category.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Validation Rules Manager */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5">
        <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
          Configurable Validation Rules ({rules.length})
        </h2>

        <form onSubmit={handleCreateRule} className="grid sm:grid-cols-2 lg:grid-cols-6 gap-3 items-end">
          <div>
            <label className="block text-xs text-slate-500 mb-1">Column</label>
            <select
              value={newCol || columns[0] || ''}
              onChange={(e) => setNewCol(e.target.value)}
              className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              {columns.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-500 mb-1">Rule Type</label>
            <select
              value={newType}
              onChange={(e) => setNewType(e.target.value as ValidationRule['rule_type'])}
              className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              <option value="non_negative">Non-Negative</option>
              <option value="range">Numeric Range</option>
              <option value="not_null">Not Null</option>
              <option value="unique">Unique Key</option>
              <option value="allowed_values">Allowed Categories</option>
              <option value="date_format">Valid Date Format</option>
              <option value="regex_format">Regex Pattern</option>
            </select>
          </div>

          {newType === 'range' && (
            <>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Min</label>
                <input
                  type="number"
                  value={minVal}
                  onChange={(e) => setMinVal(e.target.value)}
                  className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Max</label>
                <input
                  type="number"
                  value={maxVal}
                  onChange={(e) => setMaxVal(e.target.value)}
                  className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
                />
              </div>
            </>
          )}

          {newType === 'allowed_values' && (
            <div className="lg:col-span-2">
              <label className="block text-xs text-slate-500 mb-1">Allowed Values (comma-separated)</label>
              <input
                type="text"
                value={allowedVals}
                onChange={(e) => setAllowedVals(e.target.value)}
                placeholder="Rent, Mortgage, Own"
                className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              />
            </div>
          )}

          {newType === 'regex_format' && (
            <div className="lg:col-span-2">
              <label className="block text-xs text-slate-500 mb-1">Regex Pattern</label>
              <input
                type="text"
                value={regexPat}
                onChange={(e) => setRegexPat(e.target.value)}
                placeholder="^[A-Z]{2}-\d+$"
                className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              />
            </div>
          )}

          <div>
            <label className="block text-xs text-slate-500 mb-1">Severity</label>
            <select
              value={newSev}
              onChange={(e) => setNewSev(e.target.value as ValidationRule['severity'])}
              className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              <option value="Critical">Critical</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={busy}
            className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-slate-900 dark:bg-blue-600 text-white hover:opacity-90"
          >
            <Plus className="w-3.5 h-3.5" /> Add Rule
          </button>
        </form>

        <div className="divide-y divide-slate-200 dark:divide-slate-800 text-xs">
          {rules.map((r) => (
            <div key={r.id} className="py-2.5 flex items-center justify-between gap-4">
              <div>
                <span className="font-medium text-slate-900 dark:text-slate-100">{r.column_name}</span>
                <span className="mx-2 text-slate-400">·</span>
                <span className="font-mono text-blue-600 dark:text-blue-400">{r.rule_type}</span>
                {Object.keys(r.params || {}).length > 0 && (
                  <span className="ml-2 font-mono text-slate-500">{JSON.stringify(r.params)}</span>
                )}
                <span className="mx-2 text-slate-400">·</span>
                <span className={sevColor(r.severity)}>{r.severity}</span>
              </div>
              <button
                onClick={() => onDeleteRule(r.id)}
                className="p-1.5 text-slate-400 hover:text-rose-500"
                title="Remove rule"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
