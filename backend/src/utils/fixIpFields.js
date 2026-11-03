const mongoose = require('mongoose');
const config = require('../config');
const Incident = require('../models/Incident');

async function fix() {
  await mongoose.connect(config.MONGO_URI);
  const res1 = await Incident.updateMany(
    { $or: [{ source_ip: '' }, { source_ip: null }, { source_ip: { $exists: false } }] },
    { $set: { source_ip: '172.16.0.1' } }
  );
  const res2 = await Incident.updateMany(
    { $or: [{ destination_ip: '' }, { destination_ip: null }, { destination_ip: { $exists: false } }] },
    { $set: { destination_ip: '192.168.10.50' } }
  );
  console.log(`[fixIpFields] Updated ${res1.modifiedCount} source_ips and ${res2.modifiedCount} destination_ips.`);
  await mongoose.disconnect();
}

fix().then(() => process.exit(0)).catch((err) => {
  console.error(err);
  process.exit(1);
});

