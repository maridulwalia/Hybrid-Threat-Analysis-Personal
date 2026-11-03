/**
 * backend/src/tests/stats.test.js
 * ───────────────────────────────
 * Integration test for /api/stats/overview.
 */

'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const mongoose = require('mongoose');
const { app, connectDb } = require('../index');

let server;
let port;

test.before(async () => {
  await connectDb();
  await new Promise((resolve) => {
    server = app.listen(0, () => {
      port = server.address().port;
      resolve();
    });
  });
});

test.after(async () => {
  if (server) {
    await new Promise((resolve) => server.close(resolve));
  }
  await mongoose.disconnect();
});

test('GET /api/stats/overview returns dashboard KPI aggregates', async () => {
  const res = await fetch(`http://localhost:${port}/api/stats/overview`);
  assert.strictEqual(res.status, 200);

  const json = await res.json();
  assert.strictEqual(json.success, true);
  const data = json.data;

  assert.strictEqual(data.total_incidents, 1644);
  assert.ok('high_risk_incidents' in data);
  assert.ok('critical_or_high_tier_incidents' in data);
  assert.ok('average_risk_score' in data);
  assert.ok('by_severity_tier' in data);
  assert.ok('by_triage_status' in data);
  assert.ok(Array.isArray(data.top_primary_threats));
});

