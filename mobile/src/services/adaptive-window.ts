import type { Candidate } from './feed';

export const loadingPage: Candidate = {
  video_id: ':adaptive-loading:', title: null, category_name: '',
};

/** One writer per session, with generation checks on both sides of awaits. */
export class AdaptiveWindow {
  private generation = 0;
  private pending = new Map<string, AbortController>();
  private terminals = new Set<string>();
  private decisions = new Map<string, number>();

  reset() {
    this.generation++;
    this.decisions.clear();
    this.terminals.clear();
    for (const request of this.pending.values()) request.abort();
  }

  append(item: Candidate, index: number) {
    if (!item.decision_id || this.decisions.has(item.decision_id)) return false;
    this.decisions.set(item.decision_id, index);
    return true;
  }

  isFrontier(decision: string, length: number) {
    return this.decisions.get(decision) === length - 1;
  }

  reserveTerminal(decision: string) {
    if (this.terminals.has(decision)) return false;
    this.terminals.add(decision);
    return true;
  }

  releaseTerminal(decision: string) {
    this.terminals.delete(decision);
  }

  async advance(session: string, work: (current: () => boolean, signal: AbortSignal) => Promise<void>) {
    if (this.pending.has(session)) return;
    const request = new AbortController();
    this.pending.set(session, request);
    const generation = this.generation;
    try {
      await work(() => generation === this.generation, request.signal);
    } finally {
      this.pending.delete(session);
    }
  }
}
