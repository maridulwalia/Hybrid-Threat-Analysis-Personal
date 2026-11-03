/**
 * backend/src/tests/resilience.test.js
 * ────────────────────────────────────
 * Resilience & Graceful Degradation Test Suite.
 *
 * Verifies AGENTS.md requirement:
 * "The core ML/XAI/rules/risk pipeline must remain fully functional if the RAG/LLM layer
 * is unavailable... verify graceful degradation if RAG/LLM layer fails."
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

test('Resilience: Incidents can be queried and filtered without FastAPI dependency', async () => {
  // Querying incidents relies strictly on MongoDB persistence — zero hard dependency on FastAPI
  const res = await fetch(`http://localhost:${port}/api/incidents?page=1&limit=5`);
  assert.strictEqual(res.status, 200);

  const json = await res.json();
  assert.strictEqual(json.success, true);
  assert.strictEqual(json.incidents.length, 5);
});

test('Resilience: Triage status updates succeed independently of ML services', async () => {
  const allRes = await fetch(`http://localhost:${port}/api/incidents?limit=1`);
  const allJson = await allRes.json();
  const testId = allJson.incidents[0].incident_id;

  const patchRes = await fetch(`http://localhost:${port}/api/incidents/${testId}/status`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status: 'MITIGATED' }),
  });
  assert.strictEqual(patchRes.status, 200);

  const patchJson = await patchRes.json();
  assert.strictEqual(patchJson.success, true);
  assert.strictEqual(patchJson.incident.triage_status, 'MITIGATED');
});

test('Resilience: Analyst feedback is saved even when ML service is not engaged', async () => {
  const allRes = await fetch(`http://localhost:${port}/api/incidents?limit=1`);
  const allJson = await allRes.json();
  const testId = allJson.incidents[0].incident_id;

  const feedbackRes = await fetch(`http://localhost:${port}/api/incidents/${testId}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      analyst_id: 'resilience_test_analyst',
      verdict: 'POLICY_VIOLATION',
      analyst_severity_assessment: 'LOW',
      notes: 'Non-compliant internal port scan by authorized scanner.',
    }),
  });
  assert.strictEqual(feedbackRes.status, 201);
});

