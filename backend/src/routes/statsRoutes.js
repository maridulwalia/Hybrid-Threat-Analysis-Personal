/**
 * backend/src/routes/statsRoutes.js
 * ─────────────────────────────────
 * Express router mapping /api/stats endpoints.
 */

'use strict';

const express = require('express');
const router = express.Router();
const statsController = require('../controllers/statsController');

router.get('/overview', statsController.getOverviewStats);

module.exports = router;

