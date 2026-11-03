/**
 * backend/src/routes/incidentRoutes.js
 * ────────────────────────────────────
 * Express router mapping /api/incidents endpoints.
 */

'use strict';

const express = require('express');
const router = express.Router();
const incidentController = require('../controllers/incidentController');

router.get('/', incidentController.getIncidents);
router.get('/:id', incidentController.getIncidentById);
router.patch('/:id/status', incidentController.updateIncidentStatus);
router.post('/:id/feedback', incidentController.addAnalystFeedback);
router.post('/:id/decision', incidentController.requestDecisionSupport);

module.exports = router;

