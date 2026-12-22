#!/bin/sh
# First start: copy the released model files into the persistent volume.
# Later starts keep whatever is there (e.g. a promoted v2), so a restart never
# silently rolls back the live model.
mkdir -p /data/models /data/reports
if [ ! -f /data/models/registry.json ]; then
  cp -n models-release/* /data/models/ 2>/dev/null || true
fi
exec "$@"
