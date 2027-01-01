#!/usr/bin/env bash
set -euo pipefail

echo "==> Installing Python serving dependencies..."
python -m pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt

echo "==> Ensuring Node.js is available to build frontend..."
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  NODE_VER="v22.14.0"
  NODE_TAR="node-${NODE_VER}-linux-x64.tar.xz"
  echo "Downloading Node ${NODE_VER}..."
  curl -fsSL "https://nodejs.org/dist/${NODE_VER}/${NODE_TAR}" -o "/tmp/${NODE_TAR}"
  mkdir -p /tmp/node
  tar -xJf "/tmp/${NODE_TAR}" -C /tmp/node --strip-components=1
  export PATH="/tmp/node/bin:${PATH}"
  rm -f "/tmp/${NODE_TAR}"
fi

echo "==> Node $(node -v) / npm $(npm -v)"
echo "==> Installing frontend dependencies & building dist/..."
npm install --no-audit --no-fund --legacy-peer-deps
npm run build

echo "==> Cleaning build caches to save disk/memory..."
rm -rf node_modules /tmp/node ~/.npm

echo "==> Render build complete! dist/ ready:"
ls -lh dist/
