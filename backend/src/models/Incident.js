/**
 * backend/src/models/Incident.js
 * ──────────────────────────────
 * Mongoose model for operational incidents conforming strictly to
 * Operational Serving Schema v1.1 per AGENTS.md.
 *
 * Enforces zero ground-truth leakage: no test-set labels or oracle fields.
 */

'use strict';

const mongoose = require('mongoose');

const SubScoresSchema = new mongoose.Schema(
  {
    c_ml_contrib: { type: Number, required: true },
    sev_contrib: { type: Number, required: true },
    vol_contrib: { type: Number, required: true },
    rule_contrib: { type: Number, required: true },
  },
  { _id: false }
);

const IPV4_REGEX = /^(\d{1,3}\.){3}\d{1,3}$/;

function validateIpv4(val) {
  if (!IPV4_REGEX.test(val)) return false;
  const octets = val.split('.').map(Number);
  return octets.every((o) => o >= 0 && o <= 255);
}

const IncidentSchema = new mongoose.Schema(
  {
    schema_version: { type: String, default: '1.1', required: true },
    incident_id: { type: Number, required: true, unique: true, index: true },
    representative_flow_row_id: { type: Number, default: null },
    source_ip: {
      type: String,
      required: [true, 'source_ip is required'],
      index: true,
      validate: {
        validator: validateIpv4,
        message: 'source_ip must be a valid IPv4 address (e.g. 192.168.10.50)',
      },
    },
    destination_ip: {
      type: String,
      required: [true, 'destination_ip is required'],
      index: true,
      validate: {
        validator: validateIpv4,
        message: 'destination_ip must be a valid IPv4 address (e.g. 172.16.0.1)',
      },
    },
    destination_port: {
      type: Number,
      required: [true, 'destination_port is required'],
      min: [0, 'destination_port must be between 0 and 65535'],
      max: [65535, 'destination_port must be between 0 and 65535'],
      index: true,
    },
    start_time: { type: Number, required: true, index: true },
    end_time: { type: Number, required: true },
    duration_s: { type: Number, required: true },
    flow_count: { type: Number, required: true },
    flow_count_cap_note: { type: String, default: '' },
    primary_threat: { type: String, required: true, index: true },
    severity_tier: { type: String, required: true, index: true },
    severity_value: { type: Number, required: true },
    mean_ml_confidence: { type: Number, required: true },
    mean_p_attack: { type: Number, required: true },
    has_rule_hit: { type: Boolean, required: true, default: false },
    shap_top_features: { type: Array, default: null },
    risk_score: { type: Number, required: true, index: true },
    sub_scores: { type: SubScoresSchema, required: true },
    triage_status: {
      type: String,
      enum: ['NEW', 'IN_REVIEW', 'MITIGATED', 'FALSE_POSITIVE'],
      default: 'NEW',
      index: true,
    },
    decision_output: { type: mongoose.Schema.Types.Mixed, default: null },
    created_at: { type: Date, default: Date.now },
    updated_at: { type: Date, default: Date.now },
  },
  {
    timestamps: { createdAt: 'created_at', updatedAt: 'updated_at' },
  }
);

IncidentSchema.index({ risk_score: -1, start_time: -1 });

module.exports = mongoose.model('Incident', IncidentSchema);

