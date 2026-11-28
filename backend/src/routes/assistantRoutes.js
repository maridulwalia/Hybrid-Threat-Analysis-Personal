/**
 * backend/src/routes/assistantRoutes.js
 * ─────────────────────────────────────
 * Express proxy for Phase 13b Analyst Assistant (POST /api/assistant/describe).
 * Never persists user text, never creates incidents, never alters risk scores.
 */

'use strict';

const express = require('express');
const router = express.Router();
const mlServiceClient = require('../services/mlServiceClient');
const { createRateLimiter, checkLlmAllowed, recordLlmCall } = require('../middleware/abuseControls');

// Dedicated per-client rate limit for assistant describe (10 req/min per IP)
const assistantLimiter = createRateLimiter({
  windowMs: 60 * 1000,
  max: 10,
  message: 'Assistant rate limit exceeded (10 requests/min). Please slow down.',
});

router.post('/describe', assistantLimiter, async (req, res) => {
  const { text, mode } = req.body || {};
  if (typeof text !== 'string' || text.trim().length === 0) {
    return res.status(400).json({ error: 'Input text must be a non-empty string.' });
  }
  if (text.length > 1500) {
    return res.status(400).json({ error: 'Input text exceeds maximum length of 1500 characters.' });
  }

  let effectiveMode = mode || 'llm';
  let llmNotice = null;
  if (effectiveMode === 'llm') {
    const llmCheck = checkLlmAllowed();
    if (!llmCheck.allowed) {
      effectiveMode = 'fallback_only';
      llmNotice = llmCheck.reason;
      console.warn(`[assistant] LLM blocked: ${llmNotice}`);
    }
  }

  const result = await mlServiceClient.describeAssistant(text, effectiveMode);
  if (!result.success) {
    return res.status(result.status || 503).json({ error: result.error });
  }

  if (effectiveMode === 'llm') {
    recordLlmCall();
  }

  if (llmNotice && result.data) {
    result.data.llm_notice = llmNotice;
  }

  return res.status(200).json(result.data);
});

module.exports = router;
