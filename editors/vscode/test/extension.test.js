// Runs without VS Code: `vscode` and the language client are replaced by small stand-ins,
// so this checks what we send to them, not how VS Code behaves.
const test = require('node:test');
const assert = require('node:assert');
const Module = require('node:module');

function load({ config = {}, startRejects = null } = {}) {
  const calls = { clients: [], errors: [] };
  const vscode = {
    workspace: { getConfiguration: () => ({ get: (k) => config[k] }) },
    window: { showErrorMessage: (m) => calls.errors.push(m) },
  };
  class LanguageClient {
    constructor(id, name, server, options) { this.args = { id, name, server, options }; calls.clients.push(this); }
    start() { return startRejects ? Promise.reject(startRejects) : Promise.resolve(); }
    stop() { this.stopped = true; return Promise.resolve(); }
  }
  const orig = Module._load;
  Module._load = (req, ...rest) =>
    req === 'vscode' ? vscode : req === 'vscode-languageclient/node' ? { LanguageClient } : orig(req, ...rest);
  delete require.cache[require.resolve('../extension.js')];
  try { return { ext: require('../extension.js'), calls }; } finally { Module._load = orig; }
}

test('starts "cuda-live-check lsp" for CUDA files', async () => {
  const { ext, calls } = load();
  await ext.activate();
  const { server, options } = calls.clients[0].args;
  assert.deepStrictEqual(server, { command: 'cuda-live-check', args: ['lsp'] });
  assert.ok(options.documentSelector.some((s) => s.pattern === '**/*.{cu,cuh}'));
  assert.strictEqual(options.synchronize.configurationSection, 'cudaLiveCheck');
});

test('passes settings to the server and uses a custom command', async () => {
  const { ext, calls } = load({ config: {
    command: '/opt/clc/bin/cuda-live-check', nvcc: '', includeDirs: ['inc'], defines: ['FAST'],
    extraFlags: ['-arch=sm_80'], delayMs: 250, timeoutS: 60 } });
  await ext.activate();
  const { server, options } = calls.clients[0].args;
  assert.strictEqual(server.command, '/opt/clc/bin/cuda-live-check');
  assert.deepStrictEqual(options.initializationOptions, {
    nvcc: undefined, includeDirs: ['inc'], defines: ['FAST'], extraFlags: ['-arch=sm_80'], delayMs: 250, timeoutS: 60 });
});

test('a missing server shows install help instead of failing silently', async () => {
  const { ext, calls } = load({ startRejects: new Error('spawn cuda-live-check ENOENT') });
  await ext.activate();
  assert.strictEqual(calls.errors.length, 1);
  assert.match(calls.errors[0], /install\.sh/);
  assert.match(calls.errors[0], /ENOENT/);
});

test('deactivate stops the client', async () => {
  const { ext, calls } = load();
  await ext.activate();
  await ext.deactivate();
  assert.strictEqual(calls.clients[0].stopped, true);
});
