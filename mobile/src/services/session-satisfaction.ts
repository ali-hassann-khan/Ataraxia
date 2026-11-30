import { authenticatedFetch } from '@/services/auth';
import { registerInteractionSession } from '@/services/interaction-uploader';

export type SessionSatisfactionRatings = {
  recommendation_satisfaction: number;
  content_repetitiveness: number;
  perceived_feed_control: number;
};

export type SessionSatisfactionResponse = {
  survey_id: string;
  user_id: string;
  session_id: string;
  recommendation_satisfaction: number;
  content_repetitiveness: number;
  perceived_feed_control: number;
  submitted_at: string;
};

function isValidRating(value: number): boolean {
  return Number.isInteger(value) && value >= 1 && value <= 5;
}

async function getErrorMessage(response: Response): Promise<string> {
  try {
    const data = await response.json();

    if (typeof data.detail === 'string') {
      return data.detail;
    }
  } catch {
    // The response may not contain JSON.
  }

  return `Survey submission failed (${response.status}).`;
}

export async function submitSessionSatisfactionSurvey(
  sessionId: string,
  ratings: SessionSatisfactionRatings
): Promise<SessionSatisfactionResponse> {
  if (!sessionId.trim()) {
    throw new Error('A viewing session is required.');
  }

  if (
    !isValidRating(ratings.recommendation_satisfaction) ||
    !isValidRating(ratings.content_repetitiveness) ||
    !isValidRating(ratings.perceived_feed_control)
  ) {
    throw new Error('All survey ratings must be between 1 and 5.');
  }

  await registerInteractionSession(sessionId);

  const response = await authenticatedFetch('/feedback/session-satisfaction', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      session_id: sessionId,
      recommendation_satisfaction: ratings.recommendation_satisfaction,
      content_repetitiveness: ratings.content_repetitiveness,
      perceived_feed_control: ratings.perceived_feed_control,
    }),
  });

  if (!response.ok) {
    throw new Error(await getErrorMessage(response));
  }

  const data: unknown = await response.json();

  if (
    typeof data !== 'object' ||
    data === null ||
    !('survey_id' in data) ||
    typeof data.survey_id !== 'string' ||
    !('user_id' in data) ||
    typeof data.user_id !== 'string' ||
    !('session_id' in data) ||
    data.session_id !== sessionId ||
    !('recommendation_satisfaction' in data) ||
    data.recommendation_satisfaction !== ratings.recommendation_satisfaction ||
    !('content_repetitiveness' in data) ||
    data.content_repetitiveness !== ratings.content_repetitiveness ||
    !('perceived_feed_control' in data) ||
    data.perceived_feed_control !== ratings.perceived_feed_control ||
    !('submitted_at' in data) ||
    typeof data.submitted_at !== 'string' ||
    !Number.isFinite(Date.parse(data.submitted_at))
  ) {
    throw new Error('The feedback server returned an invalid survey response.');
  }

  return data as SessionSatisfactionResponse;
}
