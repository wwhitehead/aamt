/**
 * Electron host for Yare's GPU gate.
 *
 *   electron main.cjs <bundle.js>
 *
 * Loads a blank page in a hidden window, injects the bundled gate, and awaits the
 * report it returns, then prints it as one JSON line. Exit codes match
 * `gpu-gate.ts`: 0 passed · 1 a check failed · 2 no GPU (skip) · 3 the gate threw or
 * timed out.
 */
const { app, BrowserWindow } = require('electron');
const fs = require('node:fs');
const path = require('node:path');

app.commandLine.appendSwitch('enable-unsafe-webgpu');

const args = process.argv.slice(2);
const benchMode = args.includes('--bench');
const bundle = fs.readFileSync(args.filter((a) => !a.startsWith('--')).pop(), 'utf8');

app.whenReady().then(async () => {
  const timer = setTimeout(() => {
    console.log(JSON.stringify({ error: 'the gate did not report within 600 s' }));
    app.exit(3);
  }, 600_000);
  try {
    const win = new BrowserWindow({
      show: false,
      webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true },
    });
    await win.loadFile(path.join(__dirname, 'index.html'));
    const report = await win.webContents.executeJavaScript(
      `${bundle}\n;__yareGate.${benchMode ? 'bench' : 'run'}()`,
    );
    clearTimeout(timer);
    if (benchMode && report.lines) {
      for (const line of report.lines) console.log(line);
      app.exit(0);
      return;
    }
    console.log(JSON.stringify(report));
    app.exit(report.skipped ? 2 : report.checks.every((c) => c.pass) ? 0 : 1);
  } catch (e) {
    clearTimeout(timer);
    console.log(JSON.stringify({ error: String((e && e.stack) || e) }));
    app.exit(3);
  }
});
