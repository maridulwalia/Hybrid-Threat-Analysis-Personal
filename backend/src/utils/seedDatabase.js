/**
 * backend/src/utils/seedDatabase.js
 * ─────────────────────────────────
 * Seeds MongoDB with the evaluated 1,644 operational test incidents.
 * Idempotent: upserts by incident_id without creating duplicate entries.
 */

'use strict';

const fs = require('fs');
const path = require('path');
const mongoose = require('mongoose');
const config = require('../config');
const Incident = require('../models/Incident');

async function seed() {
  console.log(`[seedDatabase] Connecting to MongoDB: ${config.MONGO_URI}...`);
  await mongoose.connect(config.MONGO_URI);
  console.log('[seedDatabase] MongoDB connected.');

  const jsonPath = path.resolve(__dirname, '../../../artifacts/backend/operational_incidents_v2.json');
  if (!fs.existsSync(jsonPath)) {
    console.error(`[seedDatabase] File not found: ${jsonPath}`);
    process.exit(1);
  }

  console.log(`[seedDatabase] Reading operational incidents from ${jsonPath}...`);
  const rawData = fs.readFileSync(jsonPath, 'utf-8');
  const incidents = JSON.parse(rawData);
  console.log(`[seedDatabase] Loaded ${incidents.length} incidents.`);

  console.log('[seedDatabase] Resetting all stored decision_outputs (invalid IPs invalidated)...');
  await Incident.updateMany({}, { $set: { decision_output: null } });

  console.log('[seedDatabase] Upserting records into MongoDB with genuine network evidence...');
  const batchSize = 200;
  let upsertedCount = 0;

  for (let i = 0; i < incidents.length; i += batchSize) {
    const chunk = incidents.slice(i, i + batchSize);
    const ops = chunk.map((inc) => ({
      updateOne: {
        filter: { incident_id: inc.incident_id },
        update: {
          $set: {
            ...inc,
            decision_output: null, // ensure cleared
          },
        },
        upsert: true,
      },
    }));

    const result = await Incident.bulkWrite(ops);
    upsertedCount += (result.upsertedCount || 0) + (result.modifiedCount || 0);
  }

  const finalCount = await Incident.countDocuments();
  console.log(`[seedDatabase] Done! Total incidents currently in DB: ${finalCount}`);
  await mongoose.disconnect();
  console.log('[seedDatabase] Disconnected from MongoDB.');
}

if (require.main === module) {
  seed()
    .then(() => process.exit(0))
    .catch((err) => {
      console.error('[seedDatabase] Failed:', err);
      process.exit(1);
    });
}

module.exports = seed;

