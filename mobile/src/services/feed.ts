
export type MediaHint = { video_id: string; url: string; expires: number };

export type Candidate = {
  video_id: string;
  title: string | null;
  decision_id?: string;
  strategy?: string;
  preload_url?: string;
  media_hints?: MediaHint[];
  category_name: string;
};

export type FeedPage = {
  videos: Candidate[];
  total: number;
  next_cursor: string | null;
};

export class FeedError extends Error 
{
  constructor(message: string, public status: number) 
  {
    super(message);
  }
}

type Request = (path: string, options?: RequestInit) => Promise<Response>;

export function mergeCandidates(current: Candidate[], incoming: Candidate[]): Candidate[] 
{
  const seen = new Set(current.map(item => item.video_id));

  return [
    ...current,
    ...incoming.filter(item => {
      if (seen.has(item.video_id)) 
      {
        return false;
      }

      seen.add(item.video_id);
      return true;
    }),
  ].slice(0, 50);
}

export class FeedClient 
{
  private hintSession?: string;
  private hintDecision?: string;
  private successorVersions?: string;
  private exclusionRevision?: string;
  private speculation?: AbortController;
  private hints = new Map<string, { url: string; expires: number }>();
  private urls = new Map<string, { url: string; expires: number }>();

  constructor(private request: Request, private now = Date.now, private hintCapacity = 2, private diagnostic?: (metrics: Record<string, number>) => void, private speculative = false) {}

  private get capacity() {
    return Math.min(5, Math.max(0, Number.isFinite(this.hintCapacity) ? Math.trunc(this.hintCapacity) : 2));
  }

  async prefetch(session: string, decision: string, signal: AbortSignal): Promise<MediaHint[]> {
    if (!this.speculative || !this.capacity || this.hintSession !== session ||
        this.hintDecision !== decision || signal.aborted) return [];
    this.speculation?.abort();
    const request = new AbortController();
    this.speculation = request;
    const abort = () => request.abort();
    signal.addEventListener('abort', abort, { once: true });
    const started = this.now();
    try {
      const query = 'session_id=' + encodeURIComponent(session) + '&decision_id=' + encodeURIComponent(decision)
        + '&capacity=' + this.capacity;
      const response = await this.request('/recommendations/media-hints?' + query, {signal:request.signal});
      if (!response.ok) return [];
      const data = await response.json();
      if (request.signal.aborted || this.hintSession !== session || this.hintDecision !== decision
          || data.session_id !== session || data.decision_id !== decision
          || !Array.isArray(data.successor_versions) || data.successor_versions.length !== 2
          || !data.successor_versions.every(Number.isSafeInteger)
          || !Array.isArray(data.media_preloads)) return [];
      const hints: MediaHint[] = [];
      this.hints.clear();
      this.successorVersions = data.successor_versions.join(':');
      this.exclusionRevision = data.exclusion_revision ?? undefined;
      for (const hint of data.media_preloads) {
        if (hints.length >= Math.min(this.capacity,2)) break;
        if (!hint || typeof hint.video_id !== 'string' || this.hints.has(hint.video_id)) continue;
        try {
          const value = this.playbackEntry(hint.video_id,hint,started);
          if (value.expires <= this.now() + 30000) continue;
          this.hints.set(hint.video_id,value);
          hints.push({video_id:hint.video_id,...value});
        } catch { /* A malformed hint cannot affect playback. */ }
      }
      return hints;
    } catch {
      return []; // Media warming is best effort. No automatic retry.
    } finally {
      signal.removeEventListener('abort',abort);
      if (this.speculation === request) this.speculation = undefined;
    }
  }

  private async json(path: string, signal?: AbortSignal) 
  {
    for (let attempt = 0; ; attempt++) 
    {
      if (signal?.aborted) 
      {
        const error = new Error('Request cancelled.');
        error.name = 'AbortError';
        throw error;
      }

      try 
      {
        const response = await this.request(path, { signal });

        if (!response.ok) 
        {
          throw new FeedError( response.status === 410 ? 'Feed expired. Refresh to load a new feed.' : 'Could not load videos. Please retry.', response.status);
        }

        return await response.json();
      } 
      catch (error) 
      {
        if (signal?.aborted || (error instanceof Error && error.name === 'AuthenticationError')) 
        {
          throw error;
        }

        if ( attempt >= 1 || (error instanceof FeedError && error.status < 500 && error.status !== 429)) 
        {
          throw error;
        }

        await new Promise<void>((resolve, reject) => {
          const abort = () => {
            clearTimeout(timer);
            signal?.removeEventListener('abort', abort);
            reject(new Error('Request cancelled.'));
          };

          const timer = setTimeout(() => {
            signal?.removeEventListener('abort', abort);
            resolve();
          }, 400);

          signal?.addEventListener('abort', abort, { once: true });
        });
      }
    }
  }

  async page(cursor: string | null, signal?: AbortSignal, session?: string, after?: string): Promise<FeedPage> 
  {
    if (after) this.speculation?.abort();
    const started = this.now();

    const data = await this.json('/recommendations/feed?page_size=' + (cursor ? '45&cursor=' + encodeURIComponent(cursor) : '5') +
      (!cursor && session ? '&session_id=' + encodeURIComponent(session) + (after ? '&after=' + encodeURIComponent(after) : '') + (this.speculative ? '&speculative=true' : '') : ''), signal);

    if (signal?.aborted) throw Object.assign(new Error('Request cancelled.'), { name: 'AbortError' });

    if (!Array.isArray(data.videos) || data.videos.some((item: Candidate) => !item || typeof item.video_id !== 'string') || !Number.isInteger(data.total) ||
      data.total < 0 || data.total > 50 || (data.next_cursor !== null && typeof data.next_cursor !== 'string')) 
    {
      throw new Error('Invalid feed response. Please retry.');
    }

    if (!cursor && data.initial_playback && data.videos[0]) 
    {
      const id = data.videos[0].video_id;
      const matches = !this.speculative || (after === this.hintDecision && this.successorVersions &&
        Array.isArray(data.state_versions) && data.state_versions.join(':') === this.successorVersions &&
        (data.exclusion_revision ?? undefined) === this.exclusionRevision);
      const warmed = after && session === this.hintSession && matches ? this.hints.get(id) : undefined;
      this.cachePlayback(id, data.initial_playback, started);
      // Reuse the exact warmed URL only after the server selects this same video.
      const hit = Boolean(warmed && warmed.expires > this.now() + 30000);
      if (hit && warmed) this.urls.set(id, warmed);
      if (after && data.videos[0].decision_id) this.diagnostic?.({prefetch_hit: Number(hit)});
    }

    if (data.strategy === 'frozen_linucb_run1' && data.videos.length &&
        (data.videos.length !== 1 || !data.videos[0].decision_id || data.next_cursor)) {
      throw new Error('Invalid adaptive decision.');
    }
    if (!cursor) {
      this.speculation?.abort();
      this.hints.clear();
      this.hintSession = session;
      this.hintDecision = data.videos[0]?.decision_id;
      this.successorVersions = undefined;
      this.exclusionRevision = undefined;
      if (!this.speculative && data.videos[0]?.decision_id) {
        const hints: {video_id: string; url: string; expires: number}[] = [];
        const limit = this.capacity;
        for (const hint of [data.media_preload, ...(Array.isArray(data.media_preloads) ? data.media_preloads : [])]) {
          if (hints.length >= limit) break;
          if (!hint || typeof hint.video_id !== 'string' || hint.video_id === data.videos[0].video_id
              || this.hints.has(hint.video_id)) continue;
          try {
            const value = this.playbackEntry(hint.video_id, hint, started);
            if (value.expires <= this.now() + 30000) continue;
            this.hints.set(hint.video_id, value);
            hints.push({video_id: hint.video_id, ...value});
          } catch {
            // An invalid optional hint cannot invalidate an authoritative page.
          }
        }
        data.videos[0].media_hints = hints;
        data.videos[0].preload_url = hints[0]?.url;
      }
    }
    for (const item of data.videos) item.strategy = data.strategy;
    return data;
  }

  private playbackEntry(id: string,
    data: {
      video_id: string;
      playback_url: string;
      expires_in: number;
    },
    started: number) 
  {
    if (data.video_id !== id || typeof data.playback_url !== 'string' || !data.playback_url.startsWith('https://') || !Number.isFinite(data.expires_in) ||
      data.expires_in <= 0) 
    {
      throw new Error('Invalid playback response.');
    }

    return {
      url: data.playback_url,
      expires: started + Math.min(data.expires_in, 300) * 1000,
    };
  }

  private cachePlayback(id: string, data: {video_id: string; playback_url: string; expires_in: number}, started: number) {
    const value = this.playbackEntry(id, data, started);
    this.urls.delete(id);
    this.urls.set(id, value);

    if (this.urls.size > 4) 
    {
      this.urls.delete(this.urls.keys().next().value!);
    }

    return value;
  }

  async playback(
    id: string,
    signal?: AbortSignal,
    force = false
  ) {
    const cached = this.urls.get(id) ?? (this.speculative ? undefined : this.hints.get(id));

    if (!force && cached && cached.expires > this.now() + 30000) 
    {
      this.cachePlayback(id, {video_id:id, playback_url:cached.url, expires_in:(cached.expires-this.now())/1000}, this.now());
      this.diagnostic?.({playback_url_cache_hit: 1});
      return cached;
    }

    const started = this.now();

    this.diagnostic?.({playback_url_cache_hit: 0});
    const data = await this.json('/catalogue/videos/' + encodeURIComponent(id) + '/playback', signal);
    return this.cachePlayback(id, data, started);
  }
}
