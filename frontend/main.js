const HTML = `
<style>body{font-family:Inter,system-ui,Arial;margin:2rem;background:#0f1117;color:#c9d1d9} .card{background:#111; padding:1rem;border-radius:8px;max-width:900px;margin:auto} input,select{width:100%;padding:.5rem;margin:.4rem 0;border-radius:6px;background:#0f1117;border:1px solid #333;color:#c9d1d9}</style>
<div class="card">
  <h1>📈 Stock Price Predictor</h1>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem">
    <div>
      <label>Ticker</label>
      <input id="ticker" value="AAPL" />
    </div>
    <div>
      <label>Model</label>
      <select id="model"><option>GradientBoosting</option><option>RandomForest</option><option>LinearRegression</option><option>RidgeRegression</option><option>LassoRegression</option></select>
    </div>
    <div>
      <label>Start</label>
      <input id="start" type="date" value="2019-01-01" />
    </div>
    <div>
      <label>Horizon</label>
      <input id="horizon" type="number" value="1" />
    </div>
  </div>
  <button id="run">Run Prediction</button>
  <div id="error" style="color:#f87171;margin-top:.5rem"></div>
  <div id="metrics" style="display:none;margin-top:1rem">
    <h3>Metrics</h3>
    <pre id="metrics-json"></pre>
  </div>
  <div id="chart" style="margin-top:1rem"></div>
</div>
`;

document.getElementById('app').innerHTML = HTML;

const BACKEND = 'http://localhost:5001';

document.getElementById('run').addEventListener('click', async () => {
  const errEl = document.getElementById('error');
  errEl.textContent = '';
  const payload = {
    ticker: document.getElementById('ticker').value.trim().toUpperCase(),
    model: document.getElementById('model').value,
    start: document.getElementById('start').value,
    horizon: parseInt(document.getElementById('horizon').value) || 1,
  };
  try {
    const res = await fetch(BACKEND + '/api/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const txt = await res.text();
    let data;
    try {
      data = txt ? JSON.parse(txt) : null;
    } catch (err) {
      throw new Error('Invalid JSON response from server: ' + (txt || '[empty]'));
    }
    if (!res.ok) throw new Error((data && data.error) || 'Server error');
    document.getElementById('metrics-json').textContent = JSON.stringify(data.metrics, null, 2);
    document.getElementById('metrics').style.display = 'block';
    document.getElementById('chart').innerHTML = `<img src="data:image/png;base64,${data.chart}" style="width:100%"/>`;
  } catch (e) {
    errEl.textContent = e.message;
  }
});
