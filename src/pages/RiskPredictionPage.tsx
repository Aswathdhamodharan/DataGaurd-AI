import React, { useEffect, useState } from 'react';
import { AlertTriangle, BrainCircuit, Play, Sparkles } from 'lucide-react';
import { api } from '../services/api';
import type { MLTrainingRun } from '../types/dataguard';

interface RiskPredictionPageProps {
  datasetId: string;
  columns: string[];
  recommendedTarget: string | null;
  latestRun: MLTrainingRun | null;
  activeVersion: 'original' | 'cleaned';
  defaultSeed: number;
  onTrainingComplete: () => Promise<void>;
  onExplainRow: (rowIndex: number) => void;
}

export const RiskPredictionPage: React.FC<RiskPredictionPageProps> = ({
  datasetId,
  columns,
  recommendedTarget,
  latestRun,
  activeVersion,
  defaultSeed,
  onTrainingComplete,
  onExplainRow,
}) => {
  const [targetCol, setTargetCol] = useState<string>(latestRun?.target_column || recommendedTarget || '');
  const [taskType, setTaskType] = useState<string>('auto');
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [testSize, setTestSize] = useState<number>(0.2);
  const [randomSeed, setRandomSeed] = useState<number>(defaultSeed || 42);
  const [selectionMetric, setSelectionMetric] = useState<string>('auto');

  const [jobState, setJobState] = useState<{
    active: boolean;
    status: string;
    message: string;
    error?: string;
  }>({ active: false, status: '', message: '' });

  const [samplePreds, setSamplePreds] = useState<
    Array<{ row_index?: number; prediction: string | number; risk_probability: number | null }>
  >([]);
  const [customInput, setCustomInput] = useState<Record<string, string>>({});
  const [customResult, setCustomResult] = useState<{
    prediction: string | number;
    risk_probability: number | null;
    probabilities: Record<string, number>;
  } | null>(null);
  const [predError, setPredError] = useState<string | null>(null);

  useEffect(() => {
    setTargetCol(latestRun?.target_column || recommendedTarget || '');
    setSamplePreds([]);
    setCustomResult(null);
  }, [datasetId, recommendedTarget]);

  const toggleFeature = (col: string) => {
    if (col === targetCol) return;
    setSelectedFeatures((prev) => (prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]));
  };

  const handleTrain = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!targetCol) {
      setJobState({ active: false, status: 'Failed', message: 'Please select a target column.', error: 'Target column required.' });
      return;
    }

    setJobState({ active: true, status: 'Pending', message: 'Submitting training job...' });
    try {
      const start = await api.trainModelsAsync(datasetId, {
        version: activeVersion,
        target_column: targetCol,
        task_type: taskType,
        feature_columns: selectedFeatures.length > 0 ? selectedFeatures : undefined,
        excluded_columns: [targetCol],
        test_size: testSize,
        random_seed: randomSeed,
        selection_metric: selectionMetric,
      });

      setJobState({ active: true, status: start.status, message: start.progress_message });

      // Poll real backend job status
      let done = false;
      while (!done) {
        await new Promise((r) => setTimeout(r, 600));
        const st = await api.getJobStatus(start.job_id);
        setJobState({
          active: st.status === 'Pending' || st.status === 'Processing',
          status: st.status,
          message: st.progress_message,
          error: st.error_message,
        });
        if (st.status === 'Completed') {
          done = true;
          await onTrainingComplete();
        } else if (st.status === 'Failed') {
          done = true;
        }
      }
    } catch (err: any) {
      setJobState({
        active: false,
        status: 'Failed',
        message: 'Training failed',
        error: err?.message || 'Unable to train models.',
      });
    }
  };

  const handlePredictSampleRows = async () => {
    setPredError(null);
    try {
      const res = await api.predict(datasetId, {
        training_run_id: latestRun?.training_run_id,
        row_indices: [0, 1, 2, 3, 4, 5, 6, 7],
        version: activeVersion,
      });
      setSamplePreds(res.predictions);
    } catch (err: any) {
      setPredError(err?.message || 'Prediction failed.');
    }
  };

  const handlePredictCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!latestRun) return;
    setPredError(null);
    try {
      const record: Record<string, any> = {};
      for (const f of latestRun.feature_columns) {
        const raw = customInput[f];
        if (raw !== undefined && raw !== '') {
          const num = Number(raw);
          record[f] = !Number.isNaN(num) && raw.trim() !== '' ? num : raw;
        }
      }
      const res = await api.predict(datasetId, {
        training_run_id: latestRun.training_run_id,
        records: [record],
      });
      setCustomResult(res.predictions[0] || null);
    } catch (err: any) {
      setPredError(err?.message || 'Custom prediction failed.');
    }
  };

  return (
    <div className="space-y-6">
      {/* Training Configurator */}
      <form
        onSubmit={handleTrain}
        className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-5"
      >
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">
              Supervised Business Risk Prediction
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Trains leakage-safe Scikit-learn pipelines on {activeVersion} data with reproducible random seeds
            </p>
          </div>
          <button
            type="submit"
            disabled={jobState.active || !targetCol}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white shrink-0"
          >
            <Play className="w-3.5 h-3.5" />
            <span>{jobState.active ? 'Training Pipeline...' : 'Train & Compare Models'}</span>
          </button>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-5 gap-4">
          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Target Column (Required)</label>
            <select
              value={targetCol}
              onChange={(e) => {
                setTargetCol(e.target.value);
                setSelectedFeatures((prev) => prev.filter((c) => c !== e.target.value));
              }}
              className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              <option value="">Select target variable...</option>
              {columns.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Prediction Task</label>
            <select
              value={taskType}
              onChange={(e) => setTaskType(e.target.value)}
              className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              <option value="auto">Auto-Detect</option>
              <option value="binary_classification">Binary Classification</option>
              <option value="multiclass_classification">Multiclass Classification</option>
              <option value="regression">Regression</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Model Selection Metric</label>
            <select
              value={selectionMetric}
              onChange={(e) => setSelectionMetric(e.target.value)}
              className="w-full px-3 py-2 text-xs rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            >
              <option value="auto">Auto (F1 / R²)</option>
              <option value="f1_score">F1-Score (Balanced)</option>
              <option value="roc_auc">ROC-AUC</option>
              <option value="recall">Recall (Risk Sensitivity)</option>
              <option value="precision">Precision</option>
              <option value="accuracy">Accuracy</option>
              <option value="r2">R-Squared (Regression)</option>
              <option value="rmse">RMSE (Regression)</option>
              <option value="mae">MAE (Regression)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">
              Test Split: <span className="font-mono">{Math.round(testSize * 100)}%</span>
            </label>
            <input
              type="range"
              min={0.1}
              max={0.4}
              step={0.05}
              value={testSize}
              onChange={(e) => setTestSize(Number(e.target.value))}
              className="w-full accent-blue-600 mt-2"
            />
          </div>

          <div>
            <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1">Random Seed</label>
            <input
              type="number"
              value={randomSeed}
              onChange={(e) => setRandomSeed(Number(e.target.value))}
              className="w-full px-3 py-2 text-xs font-mono rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
            />
          </div>
        </div>

        <div>
          <label className="block text-xs text-slate-500 dark:text-slate-400 mb-1.5">
            Feature Columns ({selectedFeatures.length === 0 ? 'Auto-excludes target, IDs & date columns' : `${selectedFeatures.length} chosen`})
          </label>
          <div className="flex flex-wrap gap-1.5">
            {columns
              .filter((c) => c !== targetCol)
              .map((c) => (
                <button
                  type="button"
                  key={c}
                  onClick={() => toggleFeature(c)}
                  className={`px-2.5 py-1 text-xs rounded-md border transition-colors ${
                    selectedFeatures.includes(c)
                      ? 'bg-blue-600 text-white border-blue-600'
                      : 'border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  {c}
                </button>
              ))}
          </div>
        </div>

        {jobState.status && (
          <div
            className={`p-3 rounded-lg text-xs border ${
              jobState.status === 'Failed'
                ? 'bg-rose-50 dark:bg-rose-950/30 border-rose-200 dark:border-rose-800 text-rose-700 dark:text-rose-300'
                : jobState.status === 'Completed'
                  ? 'bg-emerald-50 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-800 text-emerald-700 dark:text-emerald-300'
                  : 'bg-slate-50 dark:bg-slate-950 border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-300'
            }`}
          >
            <span className="font-semibold">{jobState.status}:</span> {jobState.error || jobState.message}
          </div>
        )}
      </form>

      {/* Trained Model Results & Inference */}
      {latestRun && (
        <>
          {latestRun.leakage_warnings && latestRun.leakage_warnings.length > 0 && (
            <div className="p-4 rounded-xl bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800 text-xs text-amber-800 dark:text-amber-300 space-y-1">
              <div className="font-semibold flex items-center gap-1.5">
                <AlertTriangle className="w-4 h-4" /> Leakage & Feature Governance Notices
              </div>
              {latestRun.leakage_warnings.map((w, i) => (
                <div key={i}>• {w}</div>
              ))}
            </div>
          )}

          {/* Quick Batch Inference & Custom Simulator */}
          <div className="grid lg:grid-cols-2 gap-6">
            <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                    Score Dataset Records ({latestRun.best_model_name})
                  </h2>
                  <p className="text-xs text-slate-500">Target: {latestRun.target_column}</p>
                </div>
                <button
                  onClick={handlePredictSampleRows}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg bg-slate-900 dark:bg-slate-800 text-white"
                >
                  <BrainCircuit className="w-3.5 h-3.5" /> Score Rows 0–7
                </button>
              </div>

              {samplePreds.length > 0 ? (
                <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800">
                      <tr>
                        <th className="px-3 py-2">Row</th>
                        <th className="px-3 py-2">Predicted Outcome</th>
                        <th className="px-3 py-2 text-right">Risk Prob</th>
                        <th className="px-3 py-2 text-right">Explain</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800 font-mono tabular-nums">
                      {samplePreds.map((p, idx) => (
                        <tr key={idx} className="h-9">
                          <td className="px-3 py-2">{p.row_index}</td>
                          <td className="px-3 py-2 font-semibold">{String(p.prediction)}</td>
                          <td className="px-3 py-2 text-right">
                            {p.risk_probability !== null ? `${(p.risk_probability * 100).toFixed(1)}%` : '—'}
                          </td>
                          <td className="px-3 py-2 text-right">
                            <button
                              onClick={() => onExplainRow(p.row_index ?? 0)}
                              className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-sans font-medium rounded border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800"
                            >
                              <Sparkles className="w-3 h-3 text-blue-500" /> SHAP
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="py-8 text-center text-xs text-slate-500">
                  Click "Score Rows 0–7" to run live inference with the best trained pipeline.
                </div>
              )}
            </div>

            <form
              onSubmit={handlePredictCustom}
              className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4"
            >
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                    Single-Record Risk Simulator
                  </h2>
                  <p className="text-xs text-slate-500">Leave fields blank to use pipeline median/mode imputation</p>
                </div>
                <button
                  type="submit"
                  className="px-3 py-1.5 text-xs font-semibold rounded-lg bg-blue-600 text-white hover:bg-blue-700"
                >
                  Predict Record
                </button>
              </div>

              <div className="grid grid-cols-2 gap-2.5 max-h-56 overflow-y-auto pr-1">
                {latestRun.feature_columns.map((feat) => (
                  <div key={feat}>
                    <label className="block text-[11px] text-slate-500 mb-0.5 truncate">{feat}</label>
                    <input
                      type="text"
                      value={customInput[feat] || ''}
                      onChange={(e) => setCustomInput((prev) => ({ ...prev, [feat]: e.target.value }))}
                      placeholder="Auto"
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
                    />
                  </div>
                ))}
              </div>

              {predError && <div className="text-xs text-rose-500">{predError}</div>}

              {customResult && (
                <div className="p-3 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 flex items-center justify-between text-xs">
                  <div>
                    <span className="text-slate-500">Predicted Outcome: </span>
                    <span className="font-mono font-bold text-slate-900 dark:text-white">
                      {String(customResult.prediction)}
                    </span>
                  </div>
                  {customResult.risk_probability !== null && (
                    <div className="font-mono font-semibold text-blue-600 dark:text-blue-400">
                      Risk Score: {(customResult.risk_probability * 100).toFixed(1)}%
                    </div>
                  )}
                </div>
              )}
            </form>
          </div>
        </>
      )}
    </div>
  );
};
