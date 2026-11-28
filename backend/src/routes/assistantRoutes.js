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

router.post('/describe', async (req, res) => {
  const { text, mode } = req.body || {};
  if (typeof text !== 'string' || text.trim().length === 0) {
    return res.status(400).json({ error: 'Input text must be a non-empty string.' });
  }
  if (text.length > 1500) {
    return res.status(400).json({ error: 'Input text exceeds maximum length of 1500 characters.' });
  }

  const result = await mlServiceClient.describeAssistant(text, mode || 'llm');
  if (!result.success) {
    return res.status(result.status || 503).json({ error: result.error });
  }
  return res.status(200).json(result.data);
});

module.exports = router;
