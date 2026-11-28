/**
 * backend/src/tests/abuse_controls.test.js
 * ─────────────────────────────────────────
 * Verification tests for Phase 14 abuse controls:
 *   1. Per-client rate limiting at Express layer (trust-proxy aware).
 *   2. Global daily cap on LLM calls (LLM_DAILY_CAP fallback).
 *   3. Env kill switch (LLM_ENABLED=false fallback).
 */

'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const express = require('express');
const {
  getClientIp,
  createRateLimiter,
  checkLlmAllowed,
  recordLlmCall,
  resetLlmState,
} = require('../middleware/abuseControls');
const config = require('../config');

test('ABUSE CONTROL 1: getClientIp extracts trusted X-Forwarded-For client IP', () => {
  const reqWithForwarded = {
    headers: { 'x-forwarded-for': '198.51.100.22, 10.0.0.1' },
    ip: '10.0.0.1',
  };
  assert.strictEqual(getClientIp(reqWithForwarded), '198.51.100.22');

  const reqDirect = {
    headers: {},
    ip: '172.16.10.5',
  };
  assert.strictEqual(getClientIp(reqDirect), '172.16.10.5');
});

test('ABUSE CONTROL 1b: Per-client rate limiter triggers HTTP 429 when max exceeded', async () => {
  const testApp = express();
  testApp.set('trust proxy', 1);

  const limiter = createRateLimiter({ windowMs: 5000, max: 2, message: 'Too many requests' });
  testApp.get('/test-limit', limiter, (req, res) => res.json({ ok: true }));

  let server;
  let port;
  await new Promise((resolve) => {
    server = testApp.listen(0, () => {
      port = server.address().port;
      resolve();
    });
  });

  try {
    const url = `http://localhost:${port}/test-limit`;
    const headers = { 'x-forwarded-for': '203.0.113.88' };

    // Request 1: allowed
    const r1 = await fetch(url, { headers });
    assert.strictEqual(r1.status, 200);

    // Request 2: allowed
    const r2 = await fetch(url, { headers });
    assert.strictEqual(r2.status, 200);

    // Request 3: blocked (HTTP 429)
    const r3 = await fetch(url, { headers });
    assert.strictEqual(r3.status, 429);
    const j3 = await r3.json();
    assert.strictEqual(j3.success, false);
    assert.strictEqual(j3.error, 'Too many requests');

    // Different IP is not blocked
    const rOther = await fetch(url, { headers: { 'x-forwarded-for': '203.0.113.99' } });
    assert.strictEqual(rOther.status, 200);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

test('ABUSE CONTROL 2: Global daily cap on LLM calls triggers fallback', () => {
  const originalCap = config.LLM_DAILY_CAP;
  const originalEnabled = config.LLM_ENABLED;

  try {
    config.LLM_ENABLED = true;
    config.LLM_DAILY_CAP = 3;
    resetLlmState(0);

    // Calls 1..3: allowed
    assert.strictEqual(checkLlmAllowed().allowed, true);
    recordLlmCall();
    assert.strictEqual(checkLlmAllowed().allowed, true);
    recordLlmCall();
    assert.strictEqual(checkLlmAllowed().allowed, true);
    recordLlmCall();

    // Call 4: rejected by daily cap
    const check4 = checkLlmAllowed();
    assert.strictEqual(check4.allowed, false);
    assert.ok(check4.reason.includes('Daily LLM call cap reached'));
    assert.ok(check4.reason.includes('Serving deterministic fallback'));
  } finally {
    config.LLM_DAILY_CAP = originalCap;
    config.LLM_ENABLED = originalEnabled;
    resetLlmState(0);
  }
});

test('ABUSE CONTROL 3: Env kill switch LLM_ENABLED=false forces fallback immediately', () => {
  const originalEnabled = config.LLM_ENABLED;

  try {
    config.LLM_ENABLED = false;
    resetLlmState(0);

    const check = checkLlmAllowed();
    assert.strictEqual(check.allowed, false);
    assert.ok(check.reason.includes('LLM_ENABLED=false kill switch'));
    assert.ok(check.reason.includes('Serving deterministic fallback'));
  } finally {
    config.LLM_ENABLED = originalEnabled;
    resetLlmState(0);
  }
});
