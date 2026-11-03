/**
 * backend/src/tests/health.test.js
 * ────────────────────────────────
 * Integration test for GET /api/health.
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

test('GET /api/health returns composite system status', async () => {
  const response = await fetch(`http://localhost:${port}/api/health`);
  const status = response.status;
  assert.ok(status === 200 || status === 207, `Expected 200 or 207, got ${status}`);

  const data = await response.json();
  assert.strictEqual(data.service, 'backend');
  assert.strictEqual(data.mongo, 'connected');
  assert.ok('mlService' in data);
});

