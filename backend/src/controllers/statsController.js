/**
 * backend/src/controllers/statsController.js
 * ───────────────────────────────────────────
 * Aggregation controllers for dashboard KPI cards and analytics.
 */

'use strict';

const Incident = require('../models/Incident');

/**
 * GET /api/stats/overview
 * Returns aggregate metrics for SOC dashboard overview cards.
 */
async function getOverviewStats(req, res) {
  try {
    const [total, bySeverity, byStatus, byThreat, avgRisk] = await Promise.all([
      Incident.countDocuments(),
      Incident.aggregate([
        { $group: { _id: '$severity_tier', count: { $sum: 1 } } },
      ]),
      Incident.aggregate([
        { $group: { _id: '$triage_status', count: { $sum: 1 } } },
      ]),
      Incident.aggregate([
        { $group: { _id: '$primary_threat', count: { $sum: 1 } } },
        { $sort: { count: -1 } },
        { $limit: 10 },
      ]),
      Incident.aggregate([
        { $group: { _id: null, avgScore: { $avg: '$risk_score' }, maxScore: { $max: '$risk_score' } } },
      ]),
    ]);

    const highRiskCount = await Incident.countDocuments({ risk_score: { $gte: 70.0 } });
    const criticalOrHighCount = await Incident.countDocuments({
      severity_tier: { $in: ['Critical', 'High'] },
    });

    const severityMap = {};
    bySeverity.forEach((item) => {
      severityMap[item._id] = item.count;
    });

    const statusMap = {};
    byStatus.forEach((item) => {
      statusMap[item._id] = item.count;
    });

    res.json({
      success: true,
      data: {
        total_incidents: total,
        high_risk_incidents: highRiskCount,
        critical_or_high_tier_incidents: criticalOrHighCount,
        average_risk_score: avgRisk.length > 0 ? Math.round(avgRisk[0].avgScore * 100) / 100 : 0.0,
        max_risk_score: avgRisk.length > 0 ? Math.round(avgRisk[0].maxScore * 100) / 100 : 0.0,
        by_severity_tier: severityMap,
        by_triage_status: statusMap,
        top_primary_threats: byThreat.map((t) => ({ threat: t._id, count: t.count })),
      },
    });
  } catch (err) {
    console.error('[getOverviewStats] error:', err);
    res.status(500).json({ success: false, error: err.message });
  }
}

module.exports = {
  getOverviewStats,
};

