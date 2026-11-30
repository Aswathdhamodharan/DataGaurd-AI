import React from 'react';
import { Download, FileSpreadsheet, FileText, Table } from 'lucide-react';
import { triggerFileDownload } from '../services/api';
import type { DatasetDetailPayload } from '../types/dataguard';

interface ReportsPageProps {
  detail: DatasetDetailPayload | null;
  onRefreshDetail: () => void;
}

export const ReportsPage: React.FC<ReportsPageProps> = ({ detail, onRefreshDetail }) => {
  if (!detail) {
    return (
      <div className="p-8 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-xs text-slate-500">
        Select a dataset to generate analytical reports.
      </div>
    );
  }

  const { dataset, reports } = detail;

  const handleDownload = (fmt: 'pdf' | 'xlsx' | 'csv') => {
    triggerFileDownload(`/api/datasets/${dataset.id}/report?format=${fmt}`);
    setTimeout(() => onRefreshDetail(), 1200);
  };

  return (
    <div className="space-y-6">
      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5">
        <div>
          <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">
            Analytical Report Generation
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Compile real profiling stats, quality scores, anomalies, ML evaluations, SHAP findings, cleaning history, and before/after comparisons.
          </p>
        </div>

        <div className="grid md:grid-cols-3 gap-4">
          <div className="p-5 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between gap-4">
            <div className="space-y-1.5">
              <FileText className="w-5 h-5 text-rose-500" />
              <div className="font-display text-sm font-semibold">Executive PDF Report</div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Formatted multi-section governance document with tables, scores, model metrics, and recommendations.
              </p>
            </div>
            <button
              onClick={() => handleDownload('pdf')}
              className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white"
            >
              <Download className="w-3.5 h-3.5" /> Generate & Download PDF
            </button>
          </div>

          <div className="p-5 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between gap-4">
            <div className="space-y-1.5">
              <FileSpreadsheet className="w-5 h-5 text-emerald-500" />
              <div className="font-display text-sm font-semibold">Multi-Sheet Excel Workbook</div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Structured XLSX workbook containing Summary, Column Profile, Quality Issues, Anomalies, Model Metrics, and Cleaning Log sheets.
              </p>
            </div>
            <button
              onClick={() => handleDownload('xlsx')}
              className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-slate-900 dark:bg-slate-800 hover:opacity-90 text-white"
            >
              <Download className="w-3.5 h-3.5" /> Generate & Download XLSX
            </button>
          </div>

          <div className="p-5 rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex flex-col justify-between gap-4">
            <div className="space-y-1.5">
              <Table className="w-5 h-5 text-blue-500" />
              <div className="font-display text-sm font-semibold">Flat CSV Metrics Export</div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Machine-readable CSV summary of quality scores, issue counts, model evaluation metrics, and deltas.
              </p>
            </div>
            <button
              onClick={() => handleDownload('csv')}
              className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <Download className="w-3.5 h-3.5" /> Generate & Download CSV
            </button>
          </div>
        </div>
      </div>

      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
        <h2 className="font-display text-sm font-semibold">Generated Report Log ({reports.length})</h2>
        {reports.length > 0 ? (
          <div className="divide-y divide-slate-200 dark:divide-slate-800 text-xs font-mono">
            {reports.map((r) => (
              <div key={r.id} className="py-2.5 flex items-center justify-between">
                <span>
                  {r.report_format.toUpperCase()} Report · {(r.file_size_bytes / 1024).toFixed(1)} KB
                </span>
                <span className="text-slate-400">{new Date(r.created_at).toLocaleString()}</span>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-slate-500">No reports generated for this dataset yet.</div>
        )}
      </div>
    </div>
  );
};
