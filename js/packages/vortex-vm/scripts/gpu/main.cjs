/**
 * Electron host for the GPU gate.
 *
 * Runs the gate inside a real renderer, because MaiiaM OS *is* an Electron app: a
 * backend that only worked in a standalone browser would not be a backend the
 * platform can use. Exits non-zero on failure so it works as a CI gate.
 */
const { app, BrowserWindow, ipcMain } = require('electron');
const path = require('node:path');

app.commandLine.appendSwitch('enable-unsafe-webgpu');
let settled = false;

ipcMain.on('gpu-gate-result', (_e, r) => {
  for (const line of r.lines) console.log(line);
  settled = true;
  app.exit(r.ok ? 0 : 1);
});

app.whenReady().then(async () => {
  const win = new BrowserWindow({
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  win.webContents.on('console-message', (_e, _level, message) => {
    if (message.startsWith('GATE:')) console.log(message.slice(5));
  });
  await win.loadFile(path.join(__dirname, 'index.html'));
  setTimeout(() => {
    if (!settled) {
      console.log('TIMEOUT — the gate did not report within 60s');
      app.exit(2);
    }
  }, 60000);
});
