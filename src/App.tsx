import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, X, AlertCircle } from 'lucide-react';
import { LandingPage } from './components/LandingPage';
import { Layout } from './components/Layout';
import { AnomalyDetectionPage } from './pages/AnomalyDetectionPage';
import { DataCleaningPage } from './pages/DataCleaningPage';
import { DataProfilingPage } from './pages/DataProfilingPage';
import { DataQualityPage } from './pages/DataQualityPage';
import { DatasetManagementPage } from './pages/DatasetManagementPage';
import { ExplainableAIPage } from './pages/ExplainableAIPage';
import { ModelEvaluationPage } from './pages/ModelEvaluationPage';
import { OverviewPage } from './pages/OverviewPage';
import { ReportsPage } from './pages/ReportsPage';
import { SettingsPage } from './pages/SettingsPage';
import { RiskPredictionPage } from './pages/RiskPredictionPage';
import { api } from './services/api';
import type {
  ComparisonResponse,
  DatasetDetailPayload,
  DatasetSummary,
  NavSection,
  WorkspaceSettings,
} from './types/dataguard';

export default function App() {
  const [viewMode, setViewMode] = useState<'landing' | 'workspace'>('landing');
  const [activeSection, setActiveSection] = useState<NavSection>('overview');

  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string>('');
  const [activeVersion, setActiveVersion] = useState<'original' | 'cleaned'>('original');
  const [detail, setDetail] = useState<DatasetDetailPayload | null>(null);
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [samples, setSamples] = useState<
    Array<{ key: string; filename: string; name: string; description: string; recommended_target: string }>
  >([]);
  const [settings, setSettings] = useState<WorkspaceSettings>({
    theme: 'dark',
    max_upload_mb: 50,
    default_contamination: 0.05,
    default_random_seed: 42,
  });

  const [explainRowIndex, setExplainRowIndex] = useState<number>(0);
  const [busy, setBusy] = useState<boolean>(false);
  const [toast, setToast] = useState<{ type: 'success' | 'error'; text: string } | null>(null);
  const hiddenFileInputRef = useRef<HTMLInputElement | null>(null);

  const notify = (type: 'success' | 'error', text: string) => {
    setToast({ type, text });
  };

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 5000);
    return () => clearTimeout(t);
  }, [toast]);

  // Apply Tailwind .dark class on <html>
  useEffect(() => {
    const root = document.documentElement;
    if (settings.theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
  }, [settings.theme]);

  const refreshDatasetsAndActive = async (preferredId?: string) => {
    const [dsRes, sampRes, setRes] = await Promise.all([
      api.listDatasets(),
      api.getSamples(),
      api.getSettings(),
    ]);
    setDatasets(dsRes.datasets);
    setSamples(sampRes.samples);
    setSettings(setRes);

    const targetId = preferredId || activeDatasetId || dsRes.datasets[0]?.id || '';
    if (targetId) {
      setActiveDatasetId(targetId);
      await loadDatasetDetail(targetId);
    }
  };

  const loadDatasetDetail = async (id: string) => {
    const res = await api.getDatasetDetail(id);
    setDetail(res);
    setActiveVersion(res.dataset.current_version || 'original');
    if (res.dataset.has_cleaned) {
      try {
        const comp = await api.getComparison(id);
        setComparison(comp);
      } catch {
        setComparison(null);
      }
    } else {
      setComparison(null);
    }
  };

  useEffect(() => {
    refreshDatasetsAndActive().catch((err) => {
      notify('error', err?.message || 'Failed to connect to DataGuard backend.');
    });
  }, []);

  const handleSelectDataset = async (id: string) => {
    setActiveDatasetId(id);
    setBusy(true);
    try {
      await loadDatasetDetail(id);
    } catch (err: any) {
      notify('error', err?.message || 'Unable to load dataset.');
    } finally {
      setBusy(false);
    }
  };

  const handleUploadFile = async (file: File) => {
    setBusy(true);
    try {
      const ds = await api.uploadDataset(file);
      await refreshDatasetsAndActive(ds.id);
      setViewMode('workspace');
      setActiveSection('overview');
      notify('success', `Uploaded '${ds.name}' (${ds.row_count.toLocaleString()} rows) and completed profiling.`);
    } catch (err: any) {
      notify('error', err?.message || 'File upload validation failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleLoadSample = async (sampleKey: string) => {
    setBusy(true);
    try {
      const ds = await api.loadSample(sampleKey);
      await refreshDatasetsAndActive(ds.id);
      setViewMode('workspace');
      setActiveSection('overview');
      notify('success', `Loaded benchmark dataset: ${ds.name}`);
    } catch (err: any) {
      notify('error', err?.message || 'Failed to load sample dataset.');
    } finally {
      setBusy(false);
    }
  };

  const handleRefreshProfile = async () => {
    if (!activeDatasetId) return;
    setBusy(true);
    try {
      await api.runProfile(activeDatasetId, activeVersion);
      await loadDatasetDetail(activeDatasetId);
      notify('success', 'Dataset profile recomputed.');
    } catch (err: any) {
      notify('error', err?.message || 'Profiling failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleRunQualityCheck = async () => {
    if (!activeDatasetId) return;
    setBusy(true);
    try {
      await api.runQualityCheck(activeDatasetId, activeVersion);
      await loadDatasetDetail(activeDatasetId);
      notify('success', 'Quality validation completed and score updated.');
    } catch (err: any) {
      notify('error', err?.message || 'Quality check failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleRunAnomaly = async (params: {
    algorithm: 'isolation_forest' | 'lof';
    contamination: number;
    feature_columns?: string[];
  }) => {
    if (!activeDatasetId) return;
    setBusy(true);
    try {
      const res = await api.runAnomalyDetection(activeDatasetId, {
        version: activeVersion,
        algorithm: params.algorithm,
        contamination: params.contamination,
        feature_columns: params.feature_columns,
        random_seed: settings.default_random_seed,
      });
      await loadDatasetDetail(activeDatasetId);
      notify('success', `Anomaly scan flagged ${res.anomaly_count} unusual records (${res.anomaly_percentage}%).`);
    } catch (err: any) {
      notify('error', err?.message || 'Anomaly detection failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleQuickTrain = async () => {
    if (!activeDatasetId || !detail?.dataset.recommended_target) return;
    setBusy(true);
    try {
      const job = await api.trainModelsAsync(activeDatasetId, {
        version: activeVersion,
        target_column: detail.dataset.recommended_target,
        task_type: 'auto',
        test_size: 0.2,
        random_seed: settings.default_random_seed,
        selection_metric: 'auto',
      });
      let done = false;
      while (!done) {
        await new Promise((r) => setTimeout(r, 600));
        const st = await api.getJobStatus(job.job_id);
        if (st.status === 'Completed' || st.status === 'Failed') {
          done = true;
          if (st.status === 'Failed') throw new Error(st.error_message);
        }
      }
      await loadDatasetDetail(activeDatasetId);
      notify('success', `Trained supervised risk models for target '${detail.dataset.recommended_target}'.`);
    } catch (err: any) {
      notify('error', err?.message || 'Model training failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleToggleTheme = async () => {
    const next = settings.theme === 'dark' ? 'light' : 'dark';
    setSettings((s) => ({ ...s, theme: next }));
    try {
      await api.updateSettings({ theme: next });
    } catch {}
  };

  const handleSaveSettings = async (payload: Partial<WorkspaceSettings>) => {
    const updated = await api.updateSettings(payload);
    setSettings(updated);
    notify('success', 'Workspace settings saved.');
  };

  const columns = detail?.dataset.columns.map((c) => c.name) || [];

  const toastBanner = toast && (
    <div className="fixed bottom-5 right-5 z-50 max-w-md px-4 py-3 rounded-xl border shadow-lg flex items-center gap-3 text-xs font-medium bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-900 dark:text-slate-100">
      {toast.type === 'success' ? (
        <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
      ) : (
        <AlertCircle className="w-4 h-4 text-rose-500 shrink-0" />
      )}
      <span className="flex-1">{toast.text}</span>
      <button onClick={() => setToast(null)} className="text-slate-400 hover:text-slate-600">
        <X className="w-3.5 h-3.5" />
      </button>
    </div>
  );

  return (
    <>
      <input
        ref={hiddenFileInputRef}
        type="file"
        accept=".csv,.xlsx,.xls"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleUploadFile(f);
          e.target.value = '';
        }}
      />

      {viewMode === 'landing' ? (
        <LandingPage
          onEnterWorkspace={() => setViewMode('workspace')}
          onUploadFile={handleUploadFile}
          onLoadSample={handleLoadSample}
          samples={samples}
          activeDataset={detail?.dataset || datasets[0] || null}
          loadingAction={busy}
        />
      ) : (
        <Layout
          activeSection={activeSection}
          onNavigate={setActiveSection}
          onGoHome={() => setViewMode('landing')}
          datasets={datasets}
          activeDataset={detail?.dataset || null}
          onSelectDataset={handleSelectDataset}
          activeVersion={activeVersion}
          onChangeVersion={setActiveVersion}
          theme={settings.theme}
          onToggleTheme={handleToggleTheme}
          onUploadClick={() => hiddenFileInputRef.current?.click()}
        >
          {activeSection === 'overview' && (
            <OverviewPage
              detail={detail}
              comparison={comparison}
              activeVersion={activeVersion}
              onNavigate={setActiveSection}
              onQuickAnomaly={() =>
                handleRunAnomaly({ algorithm: 'isolation_forest', contamination: settings.default_contamination })
              }
              onQuickTrain={handleQuickTrain}
              busy={busy}
            />
          )}

          {activeSection === 'datasets' && (
            <DatasetManagementPage
              datasets={datasets}
              activeDataset={detail?.dataset || null}
              activeVersion={activeVersion}
              onSelectDataset={handleSelectDataset}
              onUploadFile={handleUploadFile}
              onLoadSample={handleLoadSample}
              samples={samples}
              busy={busy}
            />
          )}

          {activeSection === 'profiling' && (
            <DataProfilingPage
              profile={detail?.profile || null}
              onRefreshProfile={handleRefreshProfile}
              busy={busy}
            />
          )}

          {activeSection === 'quality' && (
            <DataQualityPage
              quality={detail?.quality || null}
              rules={detail?.rules || []}
              columns={columns}
              onRunCheck={handleRunQualityCheck}
              onAddRule={async (rule) => {
                if (!activeDatasetId) return;
                setBusy(true);
                try {
                  await api.addRule(activeDatasetId, rule);
                  await handleRunQualityCheck();
                } catch (err: any) {
                  notify('error', err?.message || 'Failed to add rule.');
                  setBusy(false);
                }
              }}
              onDeleteRule={async (ruleId) => {
                if (!activeDatasetId) return;
                setBusy(true);
                try {
                  await api.deleteRule(activeDatasetId, ruleId);
                  await handleRunQualityCheck();
                } catch (err: any) {
                  notify('error', err?.message || 'Failed to delete rule.');
                  setBusy(false);
                }
              }}
              busy={busy}
            />
          )}

          {activeSection === 'anomalies' && detail && (
            <AnomalyDetectionPage
              datasetId={detail.dataset.id}
              anomaly={detail.anomaly}
              columns={columns}
              defaultContamination={settings.default_contamination}
              onRunAnomaly={handleRunAnomaly}
              onExplainRow={(rowIdx) => {
                setExplainRowIndex(rowIdx);
                setActiveSection('explainability');
              }}
              hasTrainedModel={Boolean(detail.latest_ml_run)}
              busy={busy}
            />
          )}

          {activeSection === 'prediction' && detail && (
            <RiskPredictionPage
              datasetId={detail.dataset.id}
              columns={columns}
              recommendedTarget={detail.dataset.recommended_target}
              latestRun={detail.latest_ml_run}
              activeVersion={activeVersion}
              defaultSeed={settings.default_random_seed}
              onTrainingComplete={async () => {
                await refreshDatasetsAndActive(detail.dataset.id);
                notify('success', 'Supervised model training completed.');
              }}
              onExplainRow={(rowIdx) => {
                setExplainRowIndex(rowIdx);
                setActiveSection('explainability');
              }}
            />
          )}

          {activeSection === 'explainability' && detail && (
            <ExplainableAIPage
              datasetId={detail.dataset.id}
              latestRun={detail.latest_ml_run}
              activeVersion={activeVersion}
              initialRowIndex={explainRowIndex}
              totalRows={detail.dataset.row_count}
            />
          )}

          {activeSection === 'cleaning' && detail && (
            <DataCleaningPage
              datasetId={detail.dataset.id}
              columns={columns}
              hasCleaned={detail.dataset.has_cleaned}
              onCleanedChange={async () => {
                await refreshDatasetsAndActive(detail.dataset.id);
                notify('success', 'Dataset updated and quality metrics recalculated.');
              }}
            />
          )}

          {activeSection === 'evaluation' && detail && (
            <ModelEvaluationPage
              datasetId={detail.dataset.id}
              latestRun={detail.latest_ml_run}
              hasCleaned={detail.dataset.has_cleaned}
              columns={columns}
              recommendedTarget={detail.dataset.recommended_target}
            />
          )}

          {activeSection === 'reports' && (
            <ReportsPage
              detail={detail}
              onRefreshDetail={() => activeDatasetId && loadDatasetDetail(activeDatasetId)}
            />
          )}

          {activeSection === 'settings' && (
            <SettingsPage settings={settings} onSaveSettings={handleSaveSettings} />
          )}
        </Layout>
      )}

      {toastBanner}
    </>
  );
}
