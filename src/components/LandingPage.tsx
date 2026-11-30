import React, { useState } from 'react';
import {
  Activity,
  ArrowRight,
  BarChart3,
  BrainCircuit,
  Database,
  GitCompare,
  Layers,
  ShieldAlert,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import type { DatasetSummary } from '../types/dataguard';

interface LandingPageProps {
  onEnterWorkspace: () => void;
  onUploadFile: (file: File) => void;
  onLoadSample: (sampleKey: string) => void;
  samples: Array<{ key: string; filename: string; name: string; description: string; recommended_target: string }>;
  activeDataset: DatasetSummary | null;
  loadingAction: boolean;
}

export const LandingPage: React.FC<LandingPageProps> = ({
  onEnterWorkspace,
  onUploadFile,
  onLoadSample,
  samples,
  activeDataset,
  loadingAction,
}) => {
  const [imgError, setImgError] = useState(false);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      {/* Top Bar Contract: 3 zones */}
      <header className="max-w-[1280px] mx-auto px-6 h-20 flex items-center justify-between gap-8 border-b border-slate-200 dark:border-slate-800/80">
        <a href="#top" className="flex items-center gap-2.5 whitespace-nowrap shrink-0">
          <ShieldCheck className="w-5 h-5 text-blue-600 dark:text-blue-400" />
          <span className="font-display text-lg font-bold tracking-tight text-slate-900 dark:text-white">
            DataGuard AI
          </span>
        </a>

        <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600 dark:text-slate-300">
          <a href="#capabilities" className="hover:text-slate-900 dark:hover:text-white transition-colors whitespace-nowrap shrink-0">
            Capabilities
          </a>
          <a href="#samples" className="hover:text-slate-900 dark:hover:text-white transition-colors whitespace-nowrap shrink-0">
            Sample Datasets
          </a>
          <a href="#architecture" className="hover:text-slate-900 dark:hover:text-white transition-colors whitespace-nowrap shrink-0">
            Architecture
          </a>
          <a href="/api/docs" target="_blank" rel="noreferrer" className="hover:text-slate-900 dark:hover:text-white transition-colors whitespace-nowrap shrink-0">
            API Docs
          </a>
        </nav>

        <div className="flex items-center shrink-0">
          <button
            onClick={onEnterWorkspace}
            className="px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white transition-colors whitespace-nowrap shrink-0"
          >
            Open Workspace
          </button>
        </div>
      </header>

      {/* Hero Section */}
      <section id="top" className="max-w-[1280px] mx-auto px-6 py-14 lg:py-20">
        <div className="grid lg:grid-cols-12 gap-10 items-stretch">
          <div className="lg:col-span-6 flex flex-col justify-center space-y-6">
            <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Data Quality Governance · Anomaly Isolation · Predictive Risk Modeling
            </div>

            <h1 className="font-display text-4xl sm:text-5xl font-bold tracking-tight text-slate-900 dark:text-white leading-[1.1] [text-wrap:balance]">
              Verify dataset integrity before models ever touch production.
            </h1>

            <p className="text-base sm:text-lg text-slate-600 dark:text-slate-300 leading-relaxed max-w-xl">
              DataGuard AI profiles CSV and Excel datasets, scores completeness and rule validity, isolates unusual records with Isolation Forest, trains explainable risk models with SHAP, and measures exact before-and-after cleaning impact.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-2">
              <label className="cursor-pointer inline-flex items-center gap-2 px-5 py-3 text-sm font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white transition-colors whitespace-nowrap">
                <Upload className="w-4 h-4" />
                <span>{loadingAction ? 'Uploading...' : 'Upload Dataset'}</span>
                <input
                  type="file"
                  accept=".csv,.xlsx,.xls"
                  onChange={handleFileChange}
                  disabled={loadingAction}
                  className="hidden"
                />
              </label>

              <button
                onClick={() => (activeDataset ? onEnterWorkspace() : onLoadSample('customer_loan'))}
                disabled={loadingAction}
                className="inline-flex items-center gap-2 px-5 py-3 text-sm font-semibold rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors whitespace-nowrap"
              >
                <span>Explore Sample Dataset</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>

            <div className="pt-2 text-xs text-slate-500 dark:text-slate-400">
              All processing, anomaly detection, and Scikit-learn / SHAP inference run locally inside your backend workspace.
            </div>
          </div>

          <div className="lg:col-span-6 flex">
            <div className="w-full rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800 bg-slate-900 flex items-center justify-center min-h-[300px]">
              {!imgError ? (
                <img
                  src="/src/assets/images/hero_dataguard_platform_1796041748777.jpg"
                  alt="Isometric enterprise data quality and machine learning pipeline diagram"
                  referrerPolicy="no-referrer"
                  onError={() => setImgError(true)}
                  className="w-full h-full object-cover"
                />
              ) : (
                <div className="p-8 text-center space-y-3">
                  <Layers className="w-10 h-10 text-blue-400 mx-auto" />
                  <div className="text-sm font-medium text-slate-200">DataGuard Analytical Pipeline</div>
                  <div className="text-xs text-slate-400">Ingest · Profile · Validate · Detect · Explain · Clean</div>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Capabilities Overview */}
      <section id="capabilities" className="border-t border-slate-200 dark:border-slate-800/80 py-16">
        <div className="max-w-[1280px] mx-auto px-6 space-y-10">
          <div className="max-w-2xl space-y-2">
            <h2 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 dark:text-white">
              End-to-end analytical workflow
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              Every metric, quality score, anomaly ranking, and model explanation is computed directly from your uploaded data.
            </p>
          </div>

          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
            {[
              {
                icon: BarChart3,
                title: 'Automated Profiling & Quality Scoring',
                desc: 'Calculates summary statistics, correlations, missingness, duplicates, and a transparent 0–100 score across completeness, uniqueness, validity, and consistency.',
              },
              {
                icon: ShieldAlert,
                title: 'Unsupervised Anomaly Detection',
                desc: 'Trains Isolation Forest and Local Outlier Factor pipelines to score unusual multi-feature observations and surface contributing column deviations.',
              },
              {
                icon: BrainCircuit,
                title: 'Supervised Risk Modeling',
                desc: 'Builds leakage-safe Scikit-learn pipelines for classification and regression, comparing Logistic Regression, Random Forest, Decision Tree, and Gradient Boosting.',
              },
              {
                icon: Activity,
                title: 'Explainable AI with SHAP',
                desc: 'Computes global feature importance and per-record SHAP contributions so analysts see positive and negative drivers behind every predicted risk score.',
              },
              {
                icon: Database,
                title: 'Non-Destructive Data Cleaning',
                desc: 'Previews affected rows before applying deduplication, imputation, text standardization, type casting, or outlier capping—preserving original files with full undo.',
              },
              {
                icon: GitCompare,
                title: 'Controlled Before & After Experiments',
                desc: 'Measures data quality and ML performance before and after cleaning using identical feature definitions and identical train/test split indices.',
              },
            ].map((feat) => {
              const Icon = feat.icon;
              return (
                <div
                  key={feat.title}
                  className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3"
                >
                  <Icon className="w-5 h-5 text-blue-600 dark:text-blue-400" />
                  <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">{feat.title}</h3>
                  <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">{feat.desc}</p>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Sample Datasets Section */}
      <section id="samples" className="border-t border-slate-200 dark:border-slate-800/80 py-16">
        <div className="max-w-[1280px] mx-auto px-6 space-y-8">
          <div className="max-w-2xl space-y-2">
            <h2 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 dark:text-white">
              Reproducible benchmark datasets
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              Clearly labeled synthetic datasets seeded with missing values, duplicate rows, rule violations, anomalies, and supervised targets.
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-6">
            {samples.map((s) => (
              <div
                key={s.key}
                className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 flex flex-col justify-between gap-5"
              >
                <div className="space-y-2.5">
                  <div className="text-xs text-slate-500 dark:text-slate-400 font-mono">
                    Synthetic Benchmark · Target: {s.recommended_target}
                  </div>
                  <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">{s.name}</h3>
                  <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">{s.description}</p>
                </div>
                <button
                  onClick={() => onLoadSample(s.key)}
                  disabled={loadingAction}
                  className="w-full px-4 py-2 text-xs font-semibold rounded-lg bg-slate-900 dark:bg-slate-800 hover:bg-slate-800 dark:hover:bg-slate-700 text-white transition-colors"
                >
                  Load & Analyze Dataset
                </button>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Technology Architecture */}
      <section id="architecture" className="border-t border-slate-200 dark:border-slate-800/80 py-16">
        <div className="max-w-[1280px] mx-auto px-6 grid md:grid-cols-4 gap-6">
          {[
            { label: 'Frontend Stack', value: 'React 19 · TypeScript · Vite · Tailwind CSS · Recharts' },
            { label: 'Backend & API', value: 'Python 3.11 · FastAPI · Pydantic · Pandas · NumPy' },
            { label: 'Machine Learning', value: 'Scikit-learn · Isolation Forest · LOF · SHAP · Pipelines' },
            { label: 'Persistence & Reports', value: 'SQLite · SQLAlchemy ORM · OpenPyXL · ReportLab PDF' },
          ].map((tech) => (
            <div key={tech.label} className="space-y-1.5">
              <div className="text-xs font-medium text-slate-500 dark:text-slate-400">{tech.label}</div>
              <div className="text-sm font-medium text-slate-900 dark:text-slate-100">{tech.value}</div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
