#!/bin/bash
# Install Node 16.20.2 and webppl@0.9.15 under .tools/

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/.tools"
NODE_VERSION="16.20.2"
WEBPPL_VERSION="0.9.15"

if [ ! -x "$TOOLS/node/bin/node" ]; then
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  machine="$(uname -m)"
  case "$machine" in
    x86_64) arch="x64" ;;
    aarch64|arm64) arch="arm64" ;;
    *) echo "unsupported architecture: $machine" >&2; exit 1 ;;
  esac
  case "$os" in
    linux|darwin) ;;
    *) echo "unsupported OS: $os (need linux or darwin)" >&2; exit 1 ;;
  esac

  name="node-v${NODE_VERSION}-${os}-${arch}"
  url="https://nodejs.org/dist/v${NODE_VERSION}/${name}.tar.xz"
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  echo "downloading $url"
  curl -fsSL "$url" -o "$tmp/node.tar.xz"
  tar -xJf "$tmp/node.tar.xz" -C "$tmp"
  mkdir -p "$TOOLS"
  rm -rf "$TOOLS/node"
  mv "$tmp/$name" "$TOOLS/node"
  trap - EXIT
  rm -rf "$tmp"
fi

export PATH="$TOOLS/node/bin:$PATH"
if [ ! -x "$TOOLS/webppl/node_modules/.bin/webppl" ]; then
  mkdir -p "$TOOLS/webppl"
  echo "installing webppl@${WEBPPL_VERSION}"
  (cd "$TOOLS/webppl" && npm install "webppl@${WEBPPL_VERSION}")
fi

echo "node $($TOOLS/node/bin/node --version)"
echo "webppl $WEBPPL_VERSION at $TOOLS/webppl/node_modules/.bin/webppl"
