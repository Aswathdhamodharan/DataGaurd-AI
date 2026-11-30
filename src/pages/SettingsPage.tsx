import React, { useEffect, useState } from 'react';
import { Save } from 'lucide-react';
import type { WorkspaceSettings } from '../types/dataguard';

interface SettingsPageProps {
  settings: WorkspaceSettings;
  onSaveSettings: (payload: Partial<WorkspaceSettings>) => Promise<void>;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({ settings, onSaveSettings }) => {
  const [theme, setTheme] = useState<'dark' | 'light'>(settings.theme);
  const [maxUploadMb, setMaxUploadMb] = useState<number>(settings.max_upload_mb);
  const [defaultContamination, setDefaultContamination] = useState<number>(settings.default_contamination);
  const [defaultSeed, setDefaultSeed] = useState<number>(settings.default_random_seed);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setTheme(settings.theme);
    setMaxUploadMb(settings.max_upload_mb);
    setDefaultContamination(settings.default_contamination);
    setDefaultSeed(settings.default_random_seed);
  }, [settings]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await onSaveSettings({
        theme,
        max_upload_mb: maxUploadMb,
        default_contamination: defaultContamination,
        default_random_seed: defaultSeed,
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <form
      onSubmit={handleSubmit}
      className="max-w-2xl p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-6"
    >
      <div>
        <h1 className="font-display text-xl font-bold text-slate-900 dark:text-white">Workspace Settings</h1>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Persisted in local SQLite workspace configuration. All ML and data processing remain local.
        </p>
      </div>

      <div className="space-y-4">
        <div>
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">Interface Theme</label>
          <div className="inline-flex p-1 rounded-lg bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
            <button
              type="button"
              onClick={() => setTheme('dark')}
              className={`px-4 py-1.5 text-xs font-medium rounded-md ${
                theme === 'dark' ? 'bg-slate-900 text-white' : 'text-slate-500'
              }`}
            >
              Dark Navy & Slate
            </button>
            <button
              type="button"
              onClick={() => setTheme('light')}
              className={`px-4 py-1.5 text-xs font-medium rounded-md ${
                theme === 'light' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500'
              }`}
            >
              Light Mode
            </button>
          </div>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
            Maximum Upload Size (MB)
          </label>
          <input
            type="number"
            min={1}
            max={500}
            value={maxUploadMb}
            onChange={(e) => setMaxUploadMb(Number(e.target.value))}
            className="w-48 px-3 py-2 text-xs font-mono rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
            Default Anomaly Contamination Rate
          </label>
          <input
            type="number"
            min={0.01}
            max={0.45}
            step={0.01}
            value={defaultContamination}
            onChange={(e) => setDefaultContamination(Number(e.target.value))}
            className="w-48 px-3 py-2 text-xs font-mono rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1.5">
            Default ML Random Seed
          </label>
          <input
            type="number"
            min={0}
            value={defaultSeed}
            onChange={(e) => setDefaultSeed(Number(e.target.value))}
            className="w-48 px-3 py-2 text-xs font-mono rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800"
          />
        </div>
      </div>

      <button
        type="submit"
        disabled={saving}
        className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-blue-600 hover:bg-blue-700 text-white"
      >
        <Save className="w-3.5 h-3.5" />
        <span>{saving ? 'Saving...' : 'Save Settings'}</span>
      </button>
    </form>
  );
};
