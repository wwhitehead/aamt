/**
 * Minimal bridge: the gate must run *in the renderer*, because that is where
 * `navigator.gpu` lives. The main process only needs the verdict.
 */
const { contextBridge, ipcRenderer } = require('electron');
contextBridge.exposeInMainWorld('gateBridge', {
  report: (result) => ipcRenderer.send('gpu-gate-result', result),
});
