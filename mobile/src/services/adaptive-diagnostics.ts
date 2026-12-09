const enabled = __DEV__ && process.env.EXPO_PUBLIC_ADAPTIVE_DIAGNOSTICS === '1';
const api = process.env.EXPO_PUBLIC_API_URL;
let pending = 0;

/** Local test telemetry contains only numeric counters and timing samples. */
export function adaptiveDiagnostic(metrics: Record<string, number>) {
  if (!enabled || !api || pending >= 8) return;
  pending++;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2500);
  void fetch(api + '/_local/adaptive-diagnostics', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(metrics),
    signal: controller.signal,
  }).catch(() => {}).finally(() => {
    pending--;
    clearTimeout(timer);
  });
}
