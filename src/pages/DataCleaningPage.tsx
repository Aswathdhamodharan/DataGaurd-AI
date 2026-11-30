import React, { useEffect, useState } from 'react';
import { CheckCircle2, Download, Eye, Undo2 } from 'lucide-react';
import { api, triggerFileDownload } from '../services/api';
import type { CleaningHistoryItem } from '../types/dataguard';

interface DataCleaningPageProps {
  datasetId: string;
  columns: string[];
  hasCleaned: boolean;
  onCleanedChange: () => Promise<void>;
}

export const DataCleaningPage: React.FC<DataCleaningPageProps> = ({
  datasetId,
  columns,
  hasCleaned,
  onCleanedChange,
}) => {
  const [operationType, setOperationType] = useState<string>('remove_duplicates');
  const [columnName, setColumnName] = useState<string>(columns[0] || '');
  const [strategy, setStrategy] = useState<string>('median');
  const [constantVal, setConstantVal] = useState<string>('0');
  const [textMode, setTextMode] = useState<string>('trim_title');
  const [targetType, setTargetType] = useState<string>('numeric');
  const [rangeMin, setRangeMin] = useState<string>('0');
  const [rangeMax, setRangeMax] = useState<string>('');
  const [rangeAction, setRangeAction] = useState<string>('cap');
  const [outlierMethod, setOutlierMethod] = useState<string>('iqr_cap');
  const [newName, setNewName] = useState<string>('');

  const [previewResult, setPreviewResult] = useState<any | null>(null);
  const [history, setHistory] = useState<CleaningHistoryItem[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadHistory = async () => {
    try {
      const res = await api.getCleaningHistory(datasetId);
      setHistory(res.history);
    } catch {
      setHistory([]);
    }
  };

  useEffect(() => {
    loadHistory();
    setPreviewResult(null);
    setColumnName(columns[0] || '');
  }, [datasetId]);

  const buildParams = (): Record<string, any> => {
    if (operationType === 'impute_numeric') {
      return { strategy, constant_value: constantVal };
    }
    if (operationType === 'impute_categorical') {
      return { strategy: strategy === 'median' || strategy === 'mean' ? 'mode' : strategy, constant_value: constantVal || 'Unknown' };
    }
    if (operationType === 'standardize_text') {
      return { mode: textMode };
    }
    if (operationType === 'cast_type') {
      return { target_type: targetType };
    }
    if (operationType === 'range_filter') {
      return {
        min: rangeMin !== '' ? Number(rangeMin) : null,
        max: rangeMax !== '' ? Number(rangeMax) : null,
        action: rangeAction,
      };
    }
    if (operationType === 'handle_outliers') {
      return { method: outlierMethod, iqr_multiplier: 1.5 };
    }
    if (operationType === 'rename_column') {
      return { new_name: newName };
    }
    return { keep: 'first' };
  };

  const handlePreview = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.cleanDataset(datasetId, {
        operation_type: operationType,
        column_name: operationType === 'remove_duplicates' ? null : columnName || columns[0],
        params: buildParams(),
        preview_only: true,
      });
      setPreviewResult(res);
    } catch (err: any) {
      setError(err?.message || 'Unable to preview cleaning operation.');
    } finally {
      setBusy(false);
    }
  };

  const handleConfirmApply = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.cleanDataset(datasetId, {
        operation_type: operationType,
        column_name: operationType === 'remove_duplicates' ? null : columnName || columns[0],
        params: buildParams(),
        preview_only: false,
      });
      setPreviewResult(null);
      await loadHistory();
      await onCleanedChange();
    } catch (err: any) {
      setError(err?.message || 'Unable to apply cleaning operation.');
    } finally {
      setBusy(false);
    }
  };

  const handleUndo = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.undoCleaning(datasetId);
      setPreviewResult(null);
      await loadHistory();
      await onCleanedChange();
    } catch (err: any) {
      setError(err?.message || 'Unable to undo cleaning step.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Cleaning Builder */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">
              Interactive Data Cleaning Engine
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Original uploaded data always remains immutable. Preview exact row impact before confirming any transformation.
            </p>
          </div>
          {hasCleaned && (
            <div className="flex items-center gap-2 shrink-0">
              <button
                onClick={() => triggerFileDownload(`/api/datasets/${datasetId}/download?version=cleaned&export_format=csv`)}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <Download className="w-3.5 h-3.5" /> Cleaned CSV
              </button>
              <button
                onClick={() => triggerFileDownload(`/api/datasets/${datasetId}/download?version=cleaned&export_format=xlsx`)}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <Download className="w-3.5 h-3.5" /> Cleaned XLSX
              </button>
            </div>
          )}
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4 items-end">
          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Operation</label>
            <select
              value={operationType}
              onChange={(e) => {
                setOperationType(e.target.value);
                setPreviewResult(null);
              }}
              className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              <option value="remove_duplicates">Remove Duplicate Rows</option>
              <option value="impute_numeric">Impute Missing Numerical Values</option>
              <option value="impute_categorical">Impute Missing Categorical Values</option>
              <option value="standardize_text">Standardize Text Formatting</option>
              <option value="cast_type">Correct Column Data Type</option>
              <option value="range_filter">Apply Range Validation</option>
              <option value="handle_outliers">Handle Statistical Outliers</option>
              <option value="rename_column">Rename Column</option>
            </select>
          </div>

          {operationType !== 'remove_duplicates' && (
            <div>
              <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Target Column</label>
              <select
                value={columnName || columns[0] || ''}
                onChange={(e) => {
                  setColumnName(e.target.value);
                  setPreviewResult(null);
                }}
                className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                {columns.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
          )}

          {operationType === 'impute_numeric' && (
            <div>
              <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Strategy</label>
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                <option value="median">Median Imputation</option>
                <option value="mean">Mean Imputation</option>
                <option value="constant">Constant Value</option>
                <option value="drop_rows">Remove Rows with Missing</option>
              </select>
            </div>
          )}

          {operationType === 'impute_categorical' && (
            <div>
              <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Strategy</label>
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                <option value="mode">Mode (Most Frequent)</option>
                <option value="constant">Constant Value</option>
                <option value="drop_rows">Remove Rows with Missing</option>
              </select>
            </div>
          )}

          {(operationType === 'impute_numeric' || operationType === 'impute_categorical') && strategy === 'constant' && (
            <div>
              <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Constant Value</label>
              <input
                type="text"
                value={constantVal}
                onChange={(e) => setConstantVal(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              />
            </div>
          )}

          {operationType === 'standardize_text' && (
            <div>
              <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Formatting Rule</label>
              <select
                value={textMode}
                onChange={(e) => setTextMode(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                <option value="trim_title">Trim Whitespace + Title Case</option>
                <option value="trim_lower">Trim Whitespace + Lowercase</option>
                <option value="trim_upper">Trim Whitespace + UPPERCASE</option>
                <option value="strip_currency">Strip Currency / Percent Symbols</option>
              </select>
            </div>
          )}

          {operationType === 'cast_type' && (
            <div>
              <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Target Type</label>
              <select
                value={targetType}
                onChange={(e) => setTargetType(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                <option value="numeric">Numeric (float64)</option>
                <option value="datetime">ISO Date (YYYY-MM-DD)</option>
                <option value="string">Text String</option>
              </select>
            </div>
          )}

          {operationType === 'range_filter' && (
            <>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-xs text-slate-500 mb-1">Min</label>
                  <input
                    type="number"
                    value={rangeMin}
                    onChange={(e) => setRangeMin(e.target.value)}
                    className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
                  />
                </div>
                <div>
                  <label className="block text-xs text-slate-500 mb-1">Max</label>
                  <input
                    type="number"
                    value={rangeMax}
                    onChange={(e) => setRangeMax(e.target.value)}
                    className="w-full px-2.5 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
                  />
                </div>
              </div>
              <div>
                <label className="block text-xs text-slate-500 mb-1">Violation Action</label>
                <select
                  value={rangeAction}
                  onChange={(e) => setRangeAction(e.target.value)}
                  className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
                >
                  <option value="cap">Cap to Bounds</option>
                  <option value="set_null">Set Out-of-Range to Null</option>
                  <option value="drop_rows">Remove Out-of-Range Rows</option>
                </select>
              </div>
            </>
          )}

          {operationType === 'handle_outliers' && (
            <div>
              <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Outlier Method</label>
              <select
                value={outlierMethod}
                onChange={(e) => setOutlierMethod(e.target.value)}
                className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                <option value="iqr_cap">Winsorize / Cap at 1.5×IQR</option>
                <option value="zscore_cap">Cap at ±3.0 Standard Deviations</option>
                <option value="iqr_remove">Remove 1.5×IQR Outlier Rows</option>
              </select>
            </div>
          )}

          {operationType === 'rename_column' && (
            <div>
              <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">New Column Name</label>
              <input
                type="text"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="new_column_name"
                className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              />
            </div>
          )}

          <button
            type="button"
            onClick={handlePreview}
            disabled={busy}
            className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-slate-900 dark:bg-blue-600 text-white hover:opacity-90"
          >
            <Eye className="w-3.5 h-3.5" /> Preview Impact
          </button>
        </div>

        {error && <div className="text-xs text-rose-500">{error}</div>}

        {/* Confirmation Box */}
        {previewResult && (
          <div className="p-4 rounded-xl bg-blue-50 dark:bg-blue-950/30 border border-blue-200 dark:border-blue-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="text-xs font-semibold text-blue-900 dark:text-blue-200">
                Confirm Cleaning Transformation
              </div>
              <div className="text-xs text-blue-800 dark:text-blue-300 font-mono">
                Affected records: <strong>{previewResult.affected_rows}</strong> · Before: {previewResult.previous_summary} → After:{' '}
                {previewResult.new_summary}
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                onClick={() => setPreviewResult(null)}
                className="px-3 py-1.5 text-xs font-medium rounded-lg border border-blue-300 dark:border-blue-700"
              >
                Cancel
              </button>
              <button
                onClick={handleConfirmApply}
                disabled={busy}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white"
              >
                <CheckCircle2 className="w-3.5 h-3.5" /> Confirm & Apply
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Cleaning Audit Trail */}
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Cleaning History & Audit Trail
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Every transformation records affected rows, summaries, and snapshot state for undo
            </p>
          </div>
          {history.some((h) => !h.reverted) && (
            <button
              onClick={handleUndo}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <Undo2 className="w-3.5 h-3.5" /> Undo Last Step
            </button>
          )}
        </div>

        <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800">
              <tr>
                <th className="px-3 py-2.5">Step</th>
                <th className="px-3 py-2.5">Operation</th>
                <th className="px-3 py-2.5">Column</th>
                <th className="px-3 py-2.5 text-right">Affected</th>
                <th className="px-3 py-2.5">Transformation Summary</th>
                <th className="px-3 py-2.5">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {history.length > 0 ? (
                history.map((op) => (
                  <tr key={op.id} className={op.reverted ? 'opacity-50' : ''}>
                    <td className="px-3 py-2.5 font-mono">#{op.step_order}</td>
                    <td className="px-3 py-2.5 font-mono">{op.operation_type}</td>
                    <td className="px-3 py-2.5">{op.column_name || '—'}</td>
                    <td className="px-3 py-2.5 text-right font-mono tabular-nums">{op.affected_rows}</td>
                    <td className="px-3 py-2.5">
                      <div>{op.new_summary}</div>
                      <div className="text-[11px] text-slate-400">From: {op.previous_summary}</div>
                    </td>
                    <td className="px-3 py-2.5">{op.reverted ? 'Undone' : 'Applied'}</td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                    No cleaning operations applied yet. Original dataset is active.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
