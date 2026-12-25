/**
 * Contextual follow-up prompts offered after an agent turn finishes.
 *
 * Contract: pure text rules over the last user message and reply. Returns
 * 2–3 short user-voice suggestions; no DOM, storage or network access.
 */
function clean(value: string): string {
  return String(value || "").replace(/\s+/g, " ").trim();
}

/** Derive 2–3 engaging next-message suggestions from one finished turn. */
export function suggestFollowUps(userText: string, reply: string): string[] {
  const answer = clean(reply);
  if (!answer) return [];
  const user = clean(userText);
  const lower = answer.toLowerCase();
  const hasCode = answer.includes("```");
  const hasRisks = /\b(p0|p1|p2|risk|risks|vulnerab)/i.test(answer);
  const hasSteps = /\bnext (?:three |3 )?(?:steps|actions)\b|\bnext steps\b|\baction items\b/i.test(answer);
  const hasTests = /\b(pytest|tests?|test suite|failing|passed|warnings?)\b/i.test(lower);
  const hasPaths = /\b[\w.-]+\/[\w./-]+|\b[\w./-]+\.(?:py|ts|tsx|rs|json|md|ya?ml)\b/i.test(answer);
  const hasList = /^\s*(?:\d+[.)]|[-*])\s+/m.test(answer);
  const short = answer.length < 140;
  const greeting = /^(hi|hey|hello|thanks|thank you|yo|sup)\b/i.test(user);

  if (hasCode) {
    return ["Explain the code step by step", "Add edge-case handling", "Write tests for this"];
  }
  if ((hasRisks || hasSteps) && hasPaths) {
    return ["Walk me through the top risk", "Start with the first next action", "Show the files to change first"];
  }
  if (hasRisks) {
    return ["Explain the biggest risk", "How do I fix it?", "Show me the evidence"];
  }
  if (hasTests) {
    return ["Explain the test results", "Help me fix it step by step", "Add a regression test"];
  }
  if (hasSteps) {
    return ["Turn the first action into a plan", "What should I do next?", "Show me the priority order"];
  }
  if (hasPaths) {
    return ["Show me the files involved", "What should I change first?", "Walk me through the fix"];
  }
  if (hasList) {
    return ["Expand on the first point", "Turn this into an action plan", "Give me a concrete example"];
  }
  if (short && greeting) {
    return ["What can you help me with?", "Show me an example", "Start a task for me"];
  }
  return ["Tell me more about this", "Give me a concrete example", "What should I do next?"];
}
