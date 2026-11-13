/**
 * backend/src/tests/incidents.test.js
 * ───────────────────────────────────
 * Integration tests for /api/incidents endpoints.
 */

'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const mongoose = require('mongoose');
const { app, connectDb } = require('../index');
const Incident = require('../models/Incident');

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

test('GET /api/incidents returns paginated incidents list', async () => {
  const res = await fetch(`http://localhost:${port}/api/incidents?page=1&limit=10`);
  assert.strictEqual(res.status, 200);

  const json = await res.json();
  assert.strictEqual(json.success, true);
  assert.strictEqual(json.total, 1644);
  assert.strictEqual(json.page, 1);
  assert.strictEqual(json.limit, 10);
  assert.strictEqual(json.incidents.length, 10);

  // Assert Schema v1.1 compliance
  const first = json.incidents[0];
  assert.ok('incident_id' in first);
  assert.ok('source_ip' in first);
  assert.ok('destination_ip' in first);
  assert.ok('destination_port' in first);
  assert.ok('primary_threat' in first);
  assert.ok('severity_tier' in first);
  assert.ok('risk_score' in first);
  assert.ok('sub_scores' in first);

  // Assert zero ground truth fields exposed
  assert.strictEqual(first.incident_label, undefined);
  assert.strictEqual(first.majority_gt_label, undefined);
});

test('GET /api/incidents filters by severity_tier and min_risk', async () => {
  const res = await fetch(`http://localhost:${port}/api/incidents?severity_tier=Reconnaissance&min_risk=40`);
  assert.strictEqual(res.status, 200);

  const json = await res.json();
  assert.strictEqual(json.success, true);
  assert.ok(json.incidents.length > 0);
  for (const inc of json.incidents) {
    assert.strictEqual(inc.severity_tier, 'Reconnaissance');
    assert.ok(inc.risk_score >= 40.0);
  }
});

test('GET /api/incidents filters by min_confidence and guarantees non-overlapping pagination', async () => {
  const p1Res = await fetch(`http://localhost:${port}/api/incidents?page=1&limit=20&min_confidence=0.95`);
  const p2Res = await fetch(`http://localhost:${port}/api/incidents?page=2&limit=20&min_confidence=0.95`);
  assert.strictEqual(p1Res.status, 200);
  assert.strictEqual(p2Res.status, 200);

  const p1Json = await p1Res.json();
  const p2Json = await p2Res.json();

  assert.strictEqual(p1Json.success, true);
  assert.strictEqual(p2Json.success, true);

  for (const inc of p1Json.incidents) {
    assert.ok(inc.mean_ml_confidence >= 0.95);
  }

  // Ensure no incident IDs repeat between page 1 and page 2
  const p1Ids = new Set(p1Json.incidents.map((i) => i.incident_id));
  for (const inc of p2Json.incidents) {
    assert.strictEqual(p1Ids.has(inc.incident_id), false, `Incident ${inc.incident_id} repeated across pages`);
  }
});

test('GET /api/incidents/:id returns single incident', async () => {
  const allRes = await fetch(`http://localhost:${port}/api/incidents?limit=1`);
  const allJson = await allRes.json();
  const testId = allJson.incidents[0].incident_id;

  const res = await fetch(`http://localhost:${port}/api/incidents/${testId}`);
  assert.strictEqual(res.status, 200);

  const json = await res.json();
  assert.strictEqual(json.success, true);
  assert.strictEqual(json.incident.incident_id, testId);
});

test('PATCH /api/incidents/:id/status updates triage status', async () => {
  const allRes = await fetch(`http://localhost:${port}/api/incidents?limit=1`);
  const allJson = await allRes.json();
  const testId = allJson.incidents[0].incident_id;

  const patchRes = await fetch(`http://localhost:${port}/api/incidents/${testId}/status`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status: 'IN_REVIEW' }),
  });
  assert.strictEqual(patchRes.status, 200);

  const patchJson = await patchRes.json();
  assert.strictEqual(patchJson.success, true);
  assert.strictEqual(patchJson.incident.triage_status, 'IN_REVIEW');

  // Verify DB state
  const updatedDoc = await Incident.findOne({ incident_id: testId }).lean();
  assert.strictEqual(updatedDoc.triage_status, 'IN_REVIEW');
});

test('POST /api/incidents/:id/feedback stores analyst assessment', async () => {
  const allRes = await fetch(`http://localhost:${port}/api/incidents?limit=1`);
  const allJson = await allRes.json();
  const testId = allJson.incidents[0].incident_id;

  const feedbackRes = await fetch(`http://localhost:${port}/api/incidents/${testId}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      analyst_id: 'sec_analyst_01',
      verdict: 'CONFIRMED_ATTACK',
      analyst_severity_assessment: 'HIGH',
      notes: 'Verified multiple connection attempts consistent with port scan.',
    }),
  });
  assert.strictEqual(feedbackRes.status, 201);

  const feedbackJson = await feedbackRes.json();
  assert.strictEqual(feedbackJson.success, true);
  assert.strictEqual(feedbackJson.feedback.verdict, 'CONFIRMED_ATTACK');

  // Verify fetch incident includes feedback
  const getRes = await fetch(`http://localhost:${port}/api/incidents/${testId}`);
  const getJson = await getRes.json();
  assert.ok(getJson.feedback.length >= 1);
  assert.strictEqual(getJson.feedback[0].verdict, 'CONFIRMED_ATTACK');
});

test('SCHEMA AUDIT: IP fields have required: true and NO default values in Incident schema', () => {
  const sourcePath = Incident.schema.paths.source_ip;
  const destPath = Incident.schema.paths.destination_ip;

  // Assert NO default property or defaultValue is undefined
  assert.strictEqual(sourcePath.defaultValue, undefined, 'source_ip must NOT have a default value');
  assert.strictEqual(destPath.defaultValue, undefined, 'destination_ip must NOT have a default value');

  // Assert required: true
  assert.strictEqual(sourcePath.isRequired, true, 'source_ip must be required');
  assert.strictEqual(destPath.isRequired, true, 'destination_ip must be required');
});

test('DATA INTEGRITY: Returned incidents have valid IPv4 format, valid port range, and non-fabricated IPs', async () => {
  const res = await fetch(`http://localhost:${port}/api/incidents?limit=100`);
  assert.strictEqual(res.status, 200);

  const json = await res.json();
  assert.strictEqual(json.success, true);
  assert.ok(json.incidents.length > 0);

  const ipv4Regex = /^(\d{1,3}\.){3}\d{1,3}$/;
  const distinctSources = new Set();
  const distinctDests = new Set();

  for (const inc of json.incidents) {
    // Assert IPv4 regex
    assert.ok(ipv4Regex.test(inc.source_ip), `Invalid source_ip format: ${inc.source_ip}`);
    assert.ok(ipv4Regex.test(inc.destination_ip), `Invalid destination_ip format: ${inc.destination_ip}`);

    // Assert octets in 0-255
    const srcOctets = inc.source_ip.split('.').map(Number);
    const dstOctets = inc.destination_ip.split('.').map(Number);
    assert.ok(srcOctets.every((o) => o >= 0 && o <= 255));
    assert.ok(dstOctets.every((o) => o >= 0 && o <= 255));

    // Assert valid port range [0, 65535]
    assert.ok(Number.isInteger(inc.destination_port));
    assert.ok(inc.destination_port >= 0 && inc.destination_port <= 65535, `Port out of range: ${inc.destination_port}`);

    distinctSources.add(inc.source_ip);
    distinctDests.add(inc.destination_ip);
  }

  // Assert diversity: IPs are NOT hard-coded/fabricated single values
  assert.ok(distinctSources.size > 1, `Expected diverse source IPs, got only ${distinctSources.size}`);
  assert.ok(distinctDests.size > 1, `Expected diverse destination IPs, got only ${distinctDests.size}`);
});


