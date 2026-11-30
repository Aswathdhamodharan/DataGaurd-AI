import React, { useEffect, useState } from 'react';
import { ArrowDown, ArrowUp, Download, Search, Upload, Database } from 'lucide-react';
import { api, triggerFileDownload } from '../services/api';
import type { DatasetSummary } from '../types/dataguard';

interface DatasetManagementPageProps {
  datasets: DatasetSummary[];
  activeDataset: DatasetSummary | null;
  activeVersion: 'original' | 'cleaned';
  onSelectDataset: (id: string) => void;
  onUploadFile: (file: File) => void;
  onLoadSample: (key: string) => void;
  samples: Array<{ key: string; name: string; recommended_target: string }>;
  busy: boolean;
}

export const DatasetManagementPage: React.FC<DatasetManagementPageProps> = ({
  datasets,
  activeDataset,
  activeVersion,
  onSelectDataset,
  onUploadFile,
  onLoadSample,
  samples,
  busy,
}) => {
  const [preview, setPreview] = useState<{
    columns: string[];
    dtypes: Record<string, string>;
    page: number;
    total_pages: number;
    total_rows: number;
    filtered_rows: number;
    rows: Array<Record<string, any>>;
  } | null>(null);
  const [search, setSearch] = useState('');
  const [filterCol, setFilterCol] = useState('');
  const [filterVal, setFilterVal] = useState('');
  const [sortBy, setSortBy] = useState('');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');
  const [page, setPage] = useState(1);
  const [loadingPreview, setLoadingPreview] = useState(false);

  useEffect(() => {
    setPage(1);
    setSortBy('');
    setFilterCol('');
    setFilterVal('');
    setSearch('');
  }, [activeDataset?.id, activeVersion]);

  useEffect(() => {
    if (!activeDataset) return;
    let cancelled = false;
    setLoadingPreview(true);
    api
      .previewDataset(activeDataset.id, {
        version: activeVersion,
        page,
        page_size: 25,
        search: search || undefined,
        sort_by: sortBy || undefined,
        sort_dir: sortDir,
        filter_col: filterCol || undefined,
        filter_val: filterVal || undefined,
      })
      .then((res) => {
        if (!cancelled) setPreview(res);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLoadingPreview(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeDataset?.id, activeVersion, page, search, sortBy, sortDir, filterCol, filterVal]);

  const handleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortBy(col);
      setSortDir('asc');
    }
  };

  return (
    <div className="space-y-6">
      {/* Upload & Sample Loader */}
      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            Upload CSV or Excel Dataset
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Validates file extensions (.csv, .xlsx, .xls), empty files, corrupted sheets, duplicate column headers, and configurable upload limits.
          </p>
          <label className="flex flex-col items-center justify-center p-6 border border-dashed border-slate-300 dark:border-slate-700 rounded-xl cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-colors text-center gap-2">
            <Upload className="w-6 h-6 text-blue-600 dark:text-blue-400" />
            <span className="text-sm font-medium text-slate-800 dark:text-slate-200">
              {busy ? 'Processing upload...' : 'Click to select CSV or Excel file'}
            </span>
            <span className="text-xs text-slate-500 dark:text-slate-400">Original dataset is preserved immutably</span>
            <input
              type="file"
              accept=".csv,.xlsx,.xls"
              disabled={busy}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onUploadFile(f);
                e.target.value = '';
              }}
              className="hidden"
            />
          </label>
        </div>

        <div className="lg:col-span-7 p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Registered Datasets & Benchmark Samples
            </h2>
            <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
              {datasets.length} loaded
            </span>
          </div>
          <div className="flex flex-wrap gap-2">
            {samples.map((s) => (
              <button
                key={s.key}
                onClick={() => onLoadSample(s.key)}
                disabled={busy}
                className="px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 transition-colors"
              >
                + {s.name}
              </button>
            ))}
          </div>
          <div className="divide-y divide-slate-200 dark:divide-slate-800 max-h-48 overflow-y-auto">
            {datasets.map((d) => (
              <button
                key={d.id}
                onClick={() => onSelectDataset(d.id)}
                className={`w-full py-2.5 px-3 flex items-center justify-between text-left rounded-lg transition-colors ${
                  activeDataset?.id === d.id
                    ? 'bg-blue-50 dark:bg-blue-950/40 text-blue-700 dark:text-blue-300'
                    : 'hover:bg-slate-50 dark:hover:bg-slate-800/60'
                }`}
              >
                <div className="min-w-0">
                  <div className="text-sm font-medium truncate">{d.name}</div>
                  <div className="text-xs text-slate-500 dark:text-slate-400 font-mono">
                    {d.original_filename} · {d.row_count.toLocaleString()} rows × {d.col_count} cols
                    {d.is_synthetic ? ' · Synthetic' : ''}
                  </div>
                </div>
                <span className="text-xs font-mono shrink-0 ml-3">
                  {d.latest_quality_score !== null ? `QS ${d.latest_quality_score}` : '—'}
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Data Preview Table */}
      {activeDataset && (
        <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white flex items-center gap-2">
                <Database className="w-4 h-4 text-blue-500" />
                <span>Data Explorer ({activeVersion === 'cleaned' ? 'Cleaned' : 'Original'})</span>
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 font-mono mt-0.5">
                Showing {preview?.filtered_rows.toLocaleString() ?? 0} of {preview?.total_rows.toLocaleString() ?? activeDataset.row_count} records
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search all columns..."
                  className="pl-8 pr-3 py-1.5 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <select
                value={filterCol}
                onChange={(e) => {
                  setFilterCol(e.target.value);
                  setPage(1);
                }}
                className="px-2.5 py-1.5 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
              >
                <option value="">Filter column...</option>
                {preview?.columns.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>

              {filterCol && (
                <input
                  type="text"
                  value={filterVal}
                  onChange={(e) => {
                    setFilterVal(e.target.value);
                    setPage(1);
                  }}
                  placeholder={`Match ${filterCol}...`}
                  className="px-2.5 py-1.5 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
                />
              )}

              <button
                onClick={() =>
                  triggerFileDownload(`/api/datasets/${activeDataset.id}/download?version=${activeVersion}&export_format=csv`)
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <Download className="w-3.5 h-3.5" /> CSV
              </button>
              <button
                onClick={() =>
                  triggerFileDownload(`/api/datasets/${activeDataset.id}/download?version=${activeVersion}&export_format=xlsx`)
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <Download className="w-3.5 h-3.5" /> XLSX
              </button>
            </div>
          </div>

          <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300">
                <tr>
                  <th className="px-3 py-2.5 font-mono font-semibold whitespace-nowrap">#</th>
                  {preview?.columns.map((col) => (
                    <th key={col} className="px-3 py-2.5 whitespace-nowrap">
                      <button
                        onClick={() => handleSort(col)}
                        className="inline-flex items-center gap-1 font-semibold hover:text-blue-600 dark:hover:text-blue-400"
                      >
                        <span>{col}</span>
                        <span className="text-[10px] font-normal text-slate-400 font-mono">
                          ({preview.dtypes[col]})
                        </span>
                        {sortBy === col &&
                          (sortDir === 'asc' ? <ArrowUp className="w-3 h-3" /> : <ArrowDown className="w-3 h-3" />)}
                      </button>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {loadingPreview ? (
                  <tr>
                    <td colSpan={(preview?.columns.length || 1) + 1} className="px-4 py-8 text-center text-slate-500">
                      Loading records...
                    </td>
                  </tr>
                ) : preview && preview.rows.length > 0 ? (
                  preview.rows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/40 h-9">
                      <td className="px-3 py-2 font-mono tabular-nums text-slate-400">{row.__row_index}</td>
                      {preview.columns.map((col) => (
                        <td key={col} className="px-3 py-2 font-mono tabular-nums whitespace-nowrap max-w-[220px] truncate">
                          {row[col] === null || row[col] === undefined ? (
                            <span className="text-amber-600 dark:text-amber-400 italic">null</span>
                          ) : (
                            String(row[col])
                          )}
                        </td>
                      ))}
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={(preview?.columns.length || 1) + 1} className="px-4 py-8 text-center text-slate-500">
                      No matching records found.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {preview && (
            <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span className="font-mono tabular-nums">
                Page {preview.page} of {preview.total_pages}
              </span>
              <div className="flex items-center gap-2">
                <button
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="px-3 py-1 rounded border border-slate-200 dark:border-slate-800 disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  disabled={page >= preview.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                  className="px-3 py-1 rounded border border-slate-200 dark:border-slate-800 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
