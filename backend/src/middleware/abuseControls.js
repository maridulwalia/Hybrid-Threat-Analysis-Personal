/**
 * backend/src/middleware/abuseControls.js
 * ───────────────────────────────────────
 * Abuse controls for the Express gateway:
 *   1. Per-client in-memory rate limiting (trust-proxy aware via X-Forwarded-For).
 *   2. Global daily cap on LLM calls (env LLM_DAILY_CAP; forces deterministic fallback when reached).
 *   3. Env kill switch (LLM_ENABLED=false; forces deterministic fallback).
 */

'use strict';

const config = require('../config');

// In-memory rate limiting store: ip -> { count, resetTime }
const rateLimitStores = new Map();

/**
 * Resolves the client IP address.
 * When TRUST_PROXY_HOPS is 0 (default), X-Forwarded-For is strictly ignored to prevent spoofing.
 * When TRUST_PROXY_HOPS > 0 (e.g. Render = 1), trusted proxy hops in X-Forwarded-For are parsed.
 */
function getClientIp(req) {
  const hops = config.TRUST_PROXY_HOPS || 0;
  if (hops > 0 && req.headers['x-forwarded-for']) {
    const raw = String(req.headers['x-forwarded-for']).split(',').map((s) => s.trim()).filter(Boolean);
    if (raw.length > 0) {
      const idx = Math.max(0, raw.length - hops);
      return raw[idx] || raw[0];
    }
  }
  return req.socket?.remoteAddress || req.ip || '127.0.0.1';
}

/**
 * Creates an Express rate limiting middleware.
 */
function createRateLimiter({ windowMs = 60000, max = 60, message = 'Rate limit exceeded. Please try again later.' } = {}) {
  const store = new Map();

  return function rateLimiter(req, res, next) {
    const ip = getClientIp(req);
    const now = Date.now();

    let entry = store.get(ip);
    if (!entry || now > entry.resetTime) {
      entry = { count: 0, resetTime: now + windowMs };
      store.set(ip, entry);
    }

    entry.count += 1;
    res.setHeader('X-RateLimit-Limit', max);
    res.setHeader('X-RateLimit-Remaining', Math.max(0, max - entry.count));
    res.setHeader('X-RateLimit-Reset', Math.ceil(entry.resetTime / 1000));

    if (entry.count > max) {
      return res.status(429).json({
        success: false,
        error: message,
        retryAfterMs: entry.resetTime - now,
      });
    }

    next();
  };
}

// Global daily LLM call tracking
// Note: LLM_DAILY_CAP is stored in-memory and is per-instance (not distributed across multiple workers/replicas).
let currentDay = new Date().toISOString().slice(0, 10);
let dailyLlmCallCount = 0;

function checkDayReset() {
  const today = new Date().toISOString().slice(0, 10);
  if (today !== currentDay) {
    currentDay = today;
    dailyLlmCallCount = 0;
  }
}

/**
 * Checks whether an LLM call is allowed or must fall back.
 */
function checkLlmAllowed() {
  checkDayReset();

  if (!config.LLM_ENABLED) {
    return {
      allowed: false,
      reason: 'LLM integration disabled via LLM_ENABLED=false kill switch. Serving deterministic fallback guidance.',
    };
  }

  if (dailyLlmCallCount >= config.LLM_DAILY_CAP) {
    return {
      allowed: false,
      reason: `Daily LLM call cap reached (${config.LLM_DAILY_CAP}). Serving deterministic fallback guidance.`,
    };
  }

  return { allowed: true };
}

function recordLlmCall() {
  checkDayReset();
  dailyLlmCallCount += 1;
  return dailyLlmCallCount;
}

function getLlmStatus() {
  checkDayReset();
  return {
    dailyLlmCallCount,
    dailyCap: config.LLM_DAILY_CAP,
    enabled: config.LLM_ENABLED,
    currentDay,
  };
}

function resetLlmState(count = 0) {
  dailyLlmCallCount = count;
  currentDay = new Date().toISOString().slice(0, 10);
}

module.exports = {
  getClientIp,
  createRateLimiter,
  checkLlmAllowed,
  recordLlmCall,
  getLlmStatus,
  resetLlmState,
};
