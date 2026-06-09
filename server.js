const express = require('express');
const bodyParser = require('body-parser');
const cors = require('cors');
const { spawn } = require('child_process');
const path = require('path');

const app = express();
const PORT = process.env.PORT || 5001;

app.use(cors());
app.use(bodyParser.json({ limit: '10mb' }));

app.get('/api/health', (req, res) => {
  res.json({ status: 'ok' });
});

app.get('/api/models', (req, res) => {
  // Ask Python to list models by calling predict_cli with action=list-models
  const pythonBin = process.env.PYTHON || 'python3';
  const py = spawn(pythonBin, [path.join(__dirname, 'predict_cli.py'), '--list-models']);
  let out = '';
  py.stdout.on('data', (d) => (out += d.toString()));
  py.stderr.on('data', (d) => console.error('py err:', d.toString()));
  py.on('close', (code) => {
    try {
      const obj = JSON.parse(out || '{}');
      res.json({ models: obj.models || [] });
    } catch (e) {
      res.status(500).json({ error: 'Failed to list models', detail: e.message });
    }
  });
});

app.post('/api/predict', (req, res) => {
  const payload = req.body || {};
  const pythonBin = process.env.PYTHON || 'python3';
  const py = spawn(pythonBin, [path.join(__dirname, 'predict_cli.py')]);

  let out = '';
  let err = '';

  py.stdout.on('data', (d) => (out += d.toString()));
  py.stderr.on('data', (d) => (err += d.toString()));

  py.on('close', (code) => {
    if (code !== 0) {
      console.error('python exit', code, err);
      return res.status(500).json({ error: err || 'Python process failed' });
    }
    try {
      let obj;
      try {
        obj = JSON.parse(out);
      } catch (e) {
        // Try to extract JSON object from surrounding output
        const first = out.indexOf('{');
        const last = out.lastIndexOf('}');
        if (first !== -1 && last !== -1 && last > first) {
          const slice = out.slice(first, last + 1);
          obj = JSON.parse(slice);
        } else {
          throw e;
        }
      }
      res.json(obj);
    } catch (e) {
      res.status(500).json({ error: 'Invalid JSON from python', detail: e.message, raw: out.slice(0, 2000) });
    }
  });

  // send payload via stdin
  py.stdin.write(JSON.stringify(payload));
  py.stdin.end();
});

// Serve static frontend during production (build)
app.use(express.static(path.join(__dirname, 'frontend', 'dist')));

app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'frontend', 'index.html'));
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
