import { execSync, spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import express from 'express';
import { createProxyMiddleware } from 'http-proxy-middleware';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const BACKEND_PORT = Number(process.env.BACKEND_PORT || 8000);
const BACKEND_URL = `http://127.0.0.1:${BACKEND_PORT}`;
const IS_PROD = process.env.NODE_ENV === 'production';

let pythonProc: ChildProcess | null = null;
let backendReady = false;
let backendError: string | null = null;

function checkBackendHealth(): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.get(`${BACKEND_URL}/api/health`, (res) => {
      resolve(res.statusCode === 200);
    });
    req.on('error', () => resolve(false));
    req.setTimeout(1000, () => {
      req.destroy();
      resolve(false);
    });
  });
}

function hasValidVenv(venvPython: string): boolean {
  if (!fs.existsSync(venvPython)) return false;
  try {
    execSync(`"${venvPython}" -c "import fastapi, uvicorn, pandas, sklearn, shap, sqlalchemy, openpyxl, reportlab"`, {
      stdio: 'ignore',
    });
    return true;
  } catch {
    return false;
  }
}

function ensureDirectories(): void {
  for (const rel of ['storage/uploads', 'storage/processed', 'storage/models', 'storage/reports', 'sample_data']) {
    fs.mkdirSync(path.resolve(__dirname, rel), { recursive: true });
  }
}

function bootstrapPythonVenv(backendDir: string, venvPython: string): void {
  if (hasValidVenv(venvPython)) return;

  console.log('[server] Bootstrapping Python ML environment (backend/.venv)...');
  const uvCandidates = [
    '/root/.local/bin/uv',
    '/tmp/uv-bin/uv',
    'uv',
  ];
  let uvPath: string | null = null;
  for (const c of uvCandidates) {
    try {
      execSync(`"${c}" --version`, { stdio: 'ignore' });
      uvPath = c;
      break;
    } catch {
      // keep searching
    }
  }

  if (!uvPath) {
    console.log('[server] Installing uv package manager for fast Python dependency provisioning...');
    execSync('mkdir -p /tmp/uv-bin && curl -sSfL https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/tmp/uv-bin sh', {
      stdio: 'inherit',
    });
    uvPath = '/tmp/uv-bin/uv';
  }

  const venvDir = path.resolve(backendDir, '.venv');
  if (!fs.existsSync(venvPython)) {
    execSync(`"${uvPath}" venv "${venvDir}"`, { cwd: __dirname, stdio: 'inherit' });
  }
  const reqPath = path.resolve(backendDir, 'requirements.txt');
  execSync(`"${uvPath}" pip install --python "${venvPython}" -r "${reqPath}"`, {
    cwd: __dirname,
    stdio: 'inherit',
  });
  console.log('[server] Python ML environment provisioned.');
}

async function ensurePythonBackend(): Promise<void> {
  try {
    ensureDirectories();

    if (await checkBackendHealth()) {
      backendReady = true;
      console.log(`[server] Connected to existing FastAPI backend on ${BACKEND_URL}`);
      return;
    }

    const backendDir = path.resolve(__dirname, 'backend');
    const venvPython = path.resolve(backendDir, '.venv', 'bin', 'python');
    bootstrapPythonVenv(backendDir, venvPython);

    console.log(`[server] Starting FastAPI ML backend with ${venvPython} on port ${BACKEND_PORT}...`);
    pythonProc = spawn(
      venvPython,
      ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', String(BACKEND_PORT)],
      {
        cwd: backendDir,
        stdio: 'inherit',
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
      }
    );

    pythonProc.on('exit', (code) => {
      backendReady = false;
      if (code !== null && code !== 0) {
        backendError = `FastAPI backend exited with code ${code}`;
        console.error(`[server] ${backendError}`);
      }
    });

    for (let i = 0; i < 60; i++) {
      if (await checkBackendHealth()) {
        backendReady = true;
        backendError = null;
        console.log(`[server] FastAPI ML backend ready on ${BACKEND_URL}`);
        return;
      }
      await new Promise((r) => setTimeout(r, 500));
    }

    backendError = 'FastAPI backend did not respond within startup window.';
    console.error(`[server] ${backendError}`);
  } catch (err) {
    backendError = err instanceof Error ? err.message : String(err);
    console.error('[server] Python backend bootstrap error:', backendError);
  }
}

async function startServer(): Promise<void> {
  const app = express();

  const apiProxy = createProxyMiddleware({
    target: `${BACKEND_URL}/api`,
    changeOrigin: true,
    proxyTimeout: 120_000,
    timeout: 120_000,
  });

  // Gate /api while Python ML backend is bootstrapping so port 3000 stays live immediately
  app.use('/api', (req, res, next) => {
    if (backendReady) {
      return apiProxy(req, res, next);
    }
    if (backendError) {
      res.status(503).json({ detail: `ML backend unavailable: ${backendError}`, initializing: false });
      return;
    }
    res.status(503).json({ detail: 'ML backend is initializing. Please retry in a moment.', initializing: true });
  });

  if (!IS_PROD && fs.existsSync(path.resolve(__dirname, 'src'))) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR !== 'true',
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.resolve(distDir, 'index.html'));
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`[server] DataGuard AI running on http://0.0.0.0:${PORT}`);
    // Start/bootstrap FastAPI in background without blocking port 3000 readiness
    void ensurePythonBackend();
  });

  const shutdown = () => {
    server.close();
    if (pythonProc) {
      pythonProc.kill('SIGTERM');
    }
    process.exit(0);
  };

  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

startServer().catch((err) => {
  console.error('[server] Fatal startup error:', err);
  if (pythonProc) pythonProc.kill('SIGTERM');
  process.exit(1);
});
