/**
 * backend/src/routes/flowRoutes.js
 * ────────────────────────────────
 * Express proxy for stateless flow prediction and SHAP explanation.
 * Never creates incidents and never persists data.
 */

'use strict';

const express = require('express');
const router = express.Router();
const mlServiceClient = require('../services/mlServiceClient');

router.post('/predict', async (req, res) => {
  const result = await mlServiceClient.predictFlow(req.body);
  if (!result.success) {
    return res.status(502).json({ error: result.error });
  }
  return res.status(200).json(result.data);
});

router.post('/explain', async (req, res) => {
  const result = await mlServiceClient.explainFlow(req.body);
  if (!result.success) {
    return res.status(502).json({ error: result.error });
  }
  return res.status(200).json(result.data);
});

module.exports = router;
