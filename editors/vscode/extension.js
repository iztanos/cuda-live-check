// VS Code client for cuda-live-check. All the work happens in `cuda-live-check lsp`;
// this file only starts it and passes your settings along.
const vscode = require('vscode');
const { LanguageClient } = require('vscode-languageclient/node');

const INSTALL_HELP =
  'cuda-live-check was not found. Install it with: ' +
  'curl -fsSL https://raw.githubusercontent.com/iztanos/cuda-live-check/main/install.sh | sh ' +
  '(or set "cudaLiveCheck.command" to its full path).';

let client;

function readSettings() {
  const c = vscode.workspace.getConfiguration('cudaLiveCheck');
  return {
    nvcc: c.get('nvcc') || undefined,
    includeDirs: c.get('includeDirs') || [],
    defines: c.get('defines') || [],
    extraFlags: c.get('extraFlags') || [],
    delayMs: c.get('delayMs'),
    timeoutS: c.get('timeoutS'),
  };
}

function activate() {
  const command = vscode.workspace.getConfiguration('cudaLiveCheck').get('command') || 'cuda-live-check';
  client = new LanguageClient(
    'cudaLiveCheck',
    'cuda-live-check',
    { command, args: ['lsp'] },
    {
      documentSelector: [
        { language: 'cuda-cpp' },
        { language: 'cuda' },
        { pattern: '**/*.{cu,cuh}' },
      ],
      initializationOptions: readSettings(),
      synchronize: { configurationSection: 'cudaLiveCheck' },
    }
  );
  return client.start().catch((err) => {
    vscode.window.showErrorMessage(`${INSTALL_HELP} (${err && err.message ? err.message : err})`);
    client = undefined;
  });
}

function deactivate() {
  return client ? client.stop() : undefined;
}

module.exports = { activate, deactivate, readSettings, INSTALL_HELP };
