import { authenticatedFetch } from '@/services/auth';
import { registerInteractionSession } from '@/services/interaction-uploader';

export type FeedVarietyRequestResponse = {
  request_id: string;
  user_id: string;
  session_id: string;
  request_type: 'show_something_different';
  requested_at: string;
};

export async function requestFeedVariety(
  sessionId: string
): Promise<FeedVarietyRequestResponse> {
  if (!sessionId.trim()) {
    throw new Error('A viewing session is required.');
  }

  // Ensure the session exists before creating the foreign-key-linked request.
  await registerInteractionSession(sessionId);

  const response = await authenticatedFetch('/feedback/variety-requests', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      session_id: sessionId,
    }),
  });

  if (!response.ok) {
    let message = `Could not record your request (${response.status}).`;

    try {
      const data = await response.json();

      if (typeof data.detail === 'string') {
        message = data.detail;
      }
    } catch {
      // Keep the fallback message for non-JSON responses.
    }

    throw new Error(message);
  }

  const data: unknown = await response.json();

  if (
    typeof data !== 'object' ||
    data === null ||
    !('request_id' in data) ||
    typeof data.request_id !== 'string' ||
    !('user_id' in data) ||
    typeof data.user_id !== 'string' ||
    !('session_id' in data) ||
    data.session_id !== sessionId ||
    !('request_type' in data) ||
    data.request_type !== 'show_something_different' ||
    !('requested_at' in data) ||
    typeof data.requested_at !== 'string' ||
    !Number.isFinite(Date.parse(data.requested_at))
  ) {
    throw new Error('The feedback server returned an invalid variety-request response.');
  }

  return data as FeedVarietyRequestResponse;
}
