/**
 * backend/src/controllers/incidentController.js
 * ──────────────────────────────────────────────
 * Controllers handling incident retrieval, filtering, status updates,
 * analyst feedback, and decision-support generation.
 */

'use strict';

const Incident = require('../models/Incident');
const AnalystFeedback = require('../models/AnalystFeedback');
const mlServiceClient = require('../services/mlServiceClient');
const { checkLlmAllowed, recordLlmCall } = require('../middleware/abuseControls');

/**
 * GET /api/incidents
 * List incidents with flexible filtering, pagination, and sorting.
 */
async function getIncidents(req, res) {
  try {
    const page = Math.max(1, parseInt(req.query.page || '1', 10));
    const limit = Math.min(100, Math.max(1, parseInt(req.query.limit || '20', 10)));
    const skip = (page - 1) * limit;

    const query = {};

    if (req.query.severity_tier) {
      query.severity_tier = req.query.severity_tier;
    }
    if (req.query.primary_threat) {
      query.primary_threat = req.query.primary_threat;
    }
    if (req.query.status) {
      query.triage_status = req.query.status.toUpperCase();
    }
    if (req.query.min_risk !== undefined) {
      query.risk_score = { ...query.risk_score, $gte: parseFloat(req.query.min_risk) };
    }
    if (req.query.max_risk !== undefined) {
      query.risk_score = { ...query.risk_score, $lte: parseFloat(req.query.max_risk) };
    }
    if (req.query.search) {
      const searchRegex = new RegExp(req.query.search, 'i');
      query.$or = [{ source_ip: searchRegex }, { destination_ip: searchRegex }];
    }
    if (req.query.min_confidence !== undefined && req.query.min_confidence !== '') {
      query.mean_ml_confidence = { $gte: parseFloat(req.query.min_confidence) };
    }

    const sortBy = req.query.sort_by || 'risk_score';
    const sortOrder = req.query.order === 'asc' ? 1 : -1;
    // Secondary sort key ensures deterministic, non-repeating pagination even when scores are tied
    const sort = { [sortBy]: sortOrder, incident_id: 1 };

    const [total, incidents] = await Promise.all([
      Incident.countDocuments(query),
      Incident.find(query).sort(sort).skip(skip).limit(limit).lean(),
    ]);

    res.json({
      success: true,
      total,
      page,
      limit,
      total_pages: Math.ceil(total / limit),
      incidents,
    });
  } catch (err) {
    console.error('[getIncidents] error:', err);
    res.status(500).json({ success: false, error: err.message });
  }
}

/**
 * GET /api/incidents/:id
 * Retrieve a single incident by its unique integer incident_id.
 */
async function getIncidentById(req, res) {
  try {
    const incidentId = parseInt(req.params.id, 10);
    if (isNaN(incidentId)) {
      return res.status(400).json({ success: false, error: 'Invalid incident ID parameter.' });
    }

    const incident = await Incident.findOne({ incident_id: incidentId }).lean();
    if (!incident) {
      return res.status(404).json({ success: false, error: `Incident #${incidentId} not found.` });
    }

    // Also fetch associated feedback records
    const feedback = await AnalystFeedback.find({ incident_id: incidentId })
      .sort({ timestamp: -1 })
      .lean();

    res.json({
      success: true,
      incident,
      feedback,
    });
  } catch (err) {
    console.error('[getIncidentById] error:', err);
    res.status(500).json({ success: false, error: err.message });
  }
}

/**
 * PATCH /api/incidents/:id/status
 * Update triage status for an incident (e.g. NEW -> IN_REVIEW -> MITIGATED).
 */
async function updateIncidentStatus(req, res) {
  try {
    const incidentId = parseInt(req.params.id, 10);
    const { status } = req.body;

    const allowed = ['NEW', 'IN_REVIEW', 'MITIGATED', 'FALSE_POSITIVE'];
    if (!status || !allowed.includes(status.toUpperCase())) {
      return res.status(400).json({
        success: false,
        error: `Invalid status. Must be one of: ${allowed.join(', ')}`,
      });
    }

    const updated = await Incident.findOneAndUpdate(
      { incident_id: incidentId },
      { $set: { triage_status: status.toUpperCase(), updated_at: new Date() } },
      { returnDocument: 'after' }
    );

    if (!updated) {
      return res.status(404).json({ success: false, error: `Incident #${incidentId} not found.` });
    }

    res.json({ success: true, incident: updated });
  } catch (err) {
    console.error('[updateIncidentStatus] error:', err);
    res.status(500).json({ success: false, error: err.message });
  }
}

/**
 * POST /api/incidents/:id/feedback
 * Submit analyst feedback / validation notes.
 */
async function addAnalystFeedback(req, res) {
  try {
    const incidentId = parseInt(req.params.id, 10);
    const { verdict, analyst_severity_assessment, notes, analyst_id } = req.body;

    if (!verdict) {
      return res.status(400).json({ success: false, error: 'Verdict is required.' });
    }

    const feedback = new AnalystFeedback({
      incident_id: incidentId,
      analyst_id: analyst_id || 'analyst_primary',
      verdict,
      analyst_severity_assessment: analyst_severity_assessment || 'MEDIUM',
      notes: notes || '',
    });

    await feedback.save();

    // If analyst flagged as false positive, update status
    if (verdict === 'FALSE_POSITIVE') {
      await Incident.updateOne(
        { incident_id: incidentId },
        { $set: { triage_status: 'FALSE_POSITIVE', updated_at: new Date() } }
      );
    }

    res.status(201).json({ success: true, feedback });
  } catch (err) {
    console.error('[addAnalystFeedback] error:', err);
    res.status(500).json({ success: false, error: err.message });
  }
}

/**
 * POST /api/incidents/:id/decision
 * Request or refresh grounded decision support guidance from FastAPI.
 */
async function requestDecisionSupport(req, res) {
  try {
    const incidentId = parseInt(req.params.id, 10);
    const mode = req.body.mode || 'llm';

    const incident = await Incident.findOne({ incident_id: incidentId });
    if (!incident) {
      return res.status(404).json({ success: false, error: `Incident #${incidentId} not found.` });
    }

    let effectiveMode = mode;
    let llmNotice = null;
    if (effectiveMode === 'llm') {
      const llmCheck = checkLlmAllowed();
      if (!llmCheck.allowed) {
        effectiveMode = 'fallback_only';
        llmNotice = llmCheck.reason;
        console.warn(`[decision] LLM blocked for incident #${incidentId}: ${llmNotice}`);
      }
    }

    // Call FastAPI ML service
    const response = await mlServiceClient.recommendDecision(incident.toObject(), effectiveMode);

    if (!response.success) {
      return res.status(502).json({
        success: false,
        error: `Decision service failed: ${response.error}`,
      });
    }

    if (effectiveMode === 'llm') {
      recordLlmCall();
    }

    if (llmNotice && response.data) {
      response.data.llm_notice = llmNotice;
    }

    if (response.data && response.data.evidence_bundle) {
      const predItems = Object.fromEntries(
        Object.entries(response.data.evidence_bundle).filter(([k]) => k.startsWith('PRED-'))
      );
      console.log(`[decision] Incident #${incidentId} PRED items:`, JSON.stringify(predItems));
    }

    await Incident.updateOne(
      { incident_id: incidentId },
      { $set: { decision_output: response.data, updated_at: new Date() } }
    );

    res.json({
      success: true,
      decision: response.data,
    });
  } catch (err) {
    console.error('[requestDecisionSupport] error:', err);
    res.status(500).json({ success: false, error: err.message });
  }
}

module.exports = {
  getIncidents,
  getIncidentById,
  updateIncidentStatus,
  addAnalystFeedback,
  requestDecisionSupport,
};
