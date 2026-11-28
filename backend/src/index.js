/**
 * backend/src/index.js
 * ─────────────────────
 * Express application entry point — Phase 12 Backend Orchestration Layer.
 *
 * Exposes:
 *   GET   /api/health       — composite liveness probe (Node + Mongo + FastAPI)
 *   USE   /api/incidents    — operational incident query, status, feedback & decision routes
 *   USE   /api/stats        — aggregated analytics for SOC dashboard cards
 */

'use strict';

const express = require('express');
const cors = require('cors');
const mongoose = require('mongoose');
const config = require('./config');
const mlServiceClient = require('./services/mlServiceClient');
const incidentRoutes = require('./routes/incidentRoutes');
const statsRoutes = require('./routes/statsRoutes');
const assistantRoutes = require('./routes/assistantRoutes');
const flowRoutes = require('./routes/flowRoutes');
const { createRateLimiter } = require('./middleware/abuseControls');

const app = express();

// Configure trust proxy based on TRUST_PROXY_HOPS (default 0; Render 1)
if (config.TRUST_PROXY_HOPS > 0) {
  app.set('trust proxy', config.TRUST_PROXY_HOPS);
} else {
  app.set('trust proxy', false);
}

// ── Middleware ────────────────────────────────────────────────────────────────
app.use(
  cors({
    origin: ['http://localhost:3000', '*'], // Next.js dev server & local clients
  })
);
app.use(express.json());

// Per-client rate limiter (120 req/min for general API routes)
app.use('/api/', createRateLimiter({ windowMs: 60 * 1000, max: 120 }));

// ── Routers ───────────────────────────────────────────────────────────────────
app.use('/api/incidents', incidentRoutes);
app.use('/api/stats', statsRoutes);
app.use('/api/assistant', assistantRoutes);
app.use('/api/flows', flowRoutes);

// ── Health Probe ──────────────────────────────────────────────────────────────
/**
 * GET /api/health
 * Composite health check reporting Node runtime, MongoDB connectivity,
 * and FastAPI ML service subsystem telemetry.
 */
app.get('/api/health', async (req, res) => {
  const isMongoConnected = mongoose.connection.readyState === 1;
  const result = {
    status: 'ok',
    service: 'backend',
    mongo: isMongoConnected ? 'connected' : 'disconnected',
    mlService: null,
  };

  const mlHealth = await mlServiceClient.checkHealth();
  if (mlHealth.reachable) {
    result.mlService = mlHealth.data;
  } else {
    // Fail-safe requirement: backend stays usable even if ML service is down
    result.mlService = { status: 'unreachable', error: mlHealth.error };
    result.status = 'degraded';
  }

  const httpStatus = result.status === 'ok' && isMongoConnected ? 200 : 207;
  res.status(httpStatus).json(result);
});

// ── Database connection ───────────────────────────────────────────────────────
async function connectDb() {
  try {
    await mongoose.connect(config.MONGO_URI);
    console.log('[backend] ✅  MongoDB connected successfully');
  } catch (err) {
    console.warn(`[backend] ⚠️   MongoDB connection failed: ${err.message}`);
    console.warn('[backend]      Start MongoDB or update MONGO_URI in .env to resolve.');
  }
}

// ── Start ─────────────────────────────────────────────────────────────────────
async function start() {
  await connectDb();
  app.listen(config.PORT, () => {
    console.log(`[backend] 🚀  Listening on http://localhost:${config.PORT}`);
    console.log(`[backend]      ML service: ${config.FASTAPI_URL}`);
    console.log(`[backend]      Health:     http://localhost:${config.PORT}/api/health`);
    console.log(`[backend]      Incidents:  http://localhost:${config.PORT}/api/incidents`);
    console.log(`[backend]      Stats:      http://localhost:${config.PORT}/api/stats/overview`);
  });
}

if (require.main === module) {
  start();
}

module.exports = { app, connectDb };
