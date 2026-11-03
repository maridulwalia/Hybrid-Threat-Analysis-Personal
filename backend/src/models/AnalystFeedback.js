/**
 * backend/src/models/AnalystFeedback.js
 * ─────────────────────────────────────
 * Mongoose model for analyst validation, operational notes, and triage feedback.
 */

'use strict';

const mongoose = require('mongoose');

const AnalystFeedbackSchema = new mongoose.Schema(
  {
    incident_id: { type: Number, required: true, index: true },
    analyst_id: { type: String, default: 'analyst_primary', required: true },
    verdict: {
      type: String,
      enum: ['CONFIRMED_ATTACK', 'FALSE_POSITIVE', 'INCONCLUSIVE', 'POLICY_VIOLATION'],
      required: true,
    },
    analyst_severity_assessment: {
      type: String,
      enum: ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'INFO'],
      default: 'MEDIUM',
    },
    notes: { type: String, default: '' },
    timestamp: { type: Date, default: Date.now },
  },
  {
    timestamps: { createdAt: 'timestamp', updatedAt: false },
  }
);

module.exports = mongoose.model('AnalystFeedback', AnalystFeedbackSchema);

