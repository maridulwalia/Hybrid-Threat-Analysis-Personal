/**
 * backend/src/services/mlServiceClient.js
 * ───────────────────────────────────────
 * Resilient HTTP client communicating with the Python/FastAPI ML service.
 * Implements strict timeouts, sanitization, and graceful degradation handlers.
 */

'use strict';

const axios = require('axios');
const config = require('../config');

class MLServiceClient {
  constructor(baseUrl = config.FASTAPI_URL, timeoutMs = 8000) {
    this.baseUrl = baseUrl;
    this.timeoutMs = timeoutMs;
    this.client = axios.create({
      baseURL: this.baseUrl,
      timeout: this.timeoutMs,
      headers: {
        'Content-Type': 'application/json',
      },
    });
  }

  /**
   * Health probe for the FastAPI ML subsystem.
   */
  async checkHealth() {
    try {
      const response = await this.client.get('/health', { timeout: 3000 });
      return {
        reachable: true,
        data: response.data,
      };
    } catch (err) {
      return {
        reachable: false,
        error: err.message,
        code: err.code || 'ERR_UNREACHABLE',
      };
    }
  }

  /**
   * Real-time flow classification and rule evaluation.
   */
  async predictFlow(flowPayload) {
    try {
      const response = await this.client.post('/predict/flow', flowPayload, { timeout: 30000 });
      return { success: true, data: response.data };
    } catch (err) {
      console.warn(`[MLServiceClient] /predict/flow error: ${err.message}`);
      return {
        success: false,
        error: err.response?.data?.detail || err.message,
      };
    }
  }

  /**
   * Real-time SHAP top-5 explanation for a single flow.
   */
  async explainFlow(flowPayload) {
    try {
      const response = await this.client.post('/explain/flow', flowPayload, { timeout: 45000 });
      return { success: true, data: response.data };
    } catch (err) {
      console.warn(`[MLServiceClient] /explain/flow error: ${err.message}`);
      return {
        success: false,
        error: err.response?.data?.detail || err.message,
      };
    }
  }

  /**
   * Calibrated incident risk scoring.
   */
  async computeRiskScore(riskPayload) {
    try {
      const response = await this.client.post('/risk/score', riskPayload);
      return { success: true, data: response.data };
    } catch (err) {
      console.warn(`[MLServiceClient] /risk/score error: ${err.message}`);
      return {
        success: false,
        error: err.response?.data?.detail || err.message,
      };
    }
  }

  /**
   * MITRE ATT&CK / NIST RAG retrieval.
   */
  async retrieveKnowledge(ragPayload) {
    try {
      const response = await this.client.post('/rag/retrieve', ragPayload, { timeout: 30000 });
      return { success: true, data: response.data };
    } catch (err) {
      console.warn(`[MLServiceClient] /rag/retrieve error: ${err.message}`);
      return {
        success: false,
        error: err.response?.data?.detail || err.message,
      };
    }
  }

  /**
   * Grounded decision support with fail-safe fallback.
   */
  async recommendDecision(incident, mode = 'llm') {
    try {
      const response = await this.client.post('/decision/recommend', {
        incident,
        mode,
      }, { timeout: 45000 });
      return { success: true, data: response.data };
    } catch (err) {
      console.warn(`[MLServiceClient] /decision/recommend error: ${err.message}`);
      return {
        success: false,
        error: err.response?.data?.detail || err.message,
      };
    }
  }
  /**
   * Phase 13b: Advisory free-text description analysis (never creates incidents).
   */
  async describeAssistant(text, mode = 'llm') {
    try {
      const response = await this.client.post('/assistant/describe', {
        text,
        mode,
      }, { timeout: 45000 });
      return { success: true, status: 200, data: response.data };
    } catch (err) {
      const status = err.response?.status || 503;
      const detail = err.response?.data?.detail || err.message;
      console.warn(`[MLServiceClient] /assistant/describe error (${status}): ${detail}`);
      return {
        success: false,
        status,
        error: detail,
      };
    }
  }
}

module.exports = new MLServiceClient();

