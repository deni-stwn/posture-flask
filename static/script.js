// ==================== KONFIGURASI ====================
const API_URL = '/api/detect';
const RANGES_URL = '/api/ranges';

let stream = null;
let detectionInterval = null;
let isDetecting = false;
let isDetectionInFlight = false;
let stats = { total: 0, good: 0, bad: 0 };
let angleRanges = {};
let detectionHistory = [];
const MIN_KEYPOINT_VISIBILITY = 0.15;
const SMOOTHING_WINDOW = 7;
const captureCanvas = document.createElement('canvas');
const captureCtx = captureCanvas.getContext('2d');

// ==================== DOM ELEMENTS ====================
const video = document.getElementById('webcam');
const poseOverlay = document.getElementById('poseOverlay');
const poseCtx = poseOverlay.getContext('2d');
const annotatedImg = document.getElementById('annotated');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const statusOverlay = document.getElementById('status-overlay');
const postureStatus = document.getElementById('postureStatus');
const postureFeedback = document.getElementById('postureFeedback');
const angleDetails = document.getElementById('angleDetails');
const keypointConfidencePanel = document.getElementById('keypointConfidencePanel');
const keypointDetails = document.getElementById('keypointDetails');
const confSlider = document.getElementById('confSlider');
const confValue = document.getElementById('confValue');
const intervalSelect = document.getElementById('intervalSelect');
const showKeypointConfidence = document.getElementById('showKeypointConfidence');

function icon(name) {
  return `<svg class="icon" aria-hidden="true"><use href="#icon-${name}"></use></svg>`;
}

// ==================== INIT ====================
window.addEventListener('DOMContentLoaded', async () => {
  // Setup tabs
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.mode));
  });

  // Setup confidence slider
  confSlider.addEventListener('input', () => {
    confValue.textContent = confSlider.value;
  });

  // Setup interval change
  intervalSelect.addEventListener('change', () => {
    if (isDetecting) {
      clearTimeout(detectionInterval);
      scheduleDetection(0);
    }
  });

  showKeypointConfidence.addEventListener('change', () => {
    syncKeypointConfidencePanel();
  });
  syncKeypointConfidencePanel();

  // Load range table
  await loadRangeTable();

  // Setup file upload
  document.getElementById('fileInput').addEventListener('change', handleFileUpload);

  // Health check
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    console.log('Server connected:', data);
  } catch (err) {
    console.error('Server not responding:', err);
  }
});

// ==================== TABS ====================
function switchTab(mode) {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });
  document.querySelectorAll('.mode-content').forEach(div => {
    div.classList.toggle('active', div.id === `mode-${mode}`);
  });
}

// ==================== WEBCAM START ====================
startBtn.addEventListener('click', async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' },
      audio: false
    });

    video.srcObject = stream;
    annotatedImg.style.display = 'none';
    annotatedImg.src = '';
    clearPoseOverlay();
    keypointDetails.innerHTML = '<p class="empty-state">Confidence keypoint akan tampil saat deteksi berjalan</p>';

    video.onloadedmetadata = () => {
      isDetecting = true;
      scheduleDetection(0);
    };

    statusOverlay.innerHTML = `${icon('live')} LIVE - Deteksi berjalan`;
    startBtn.disabled = true;
    stopBtn.disabled = false;

    // Reset stats
    stats = { total: 0, good: 0, bad: 0 };
    detectionHistory = [];
    updateStats();

  } catch (err) {
    alert('Gagal akses webcam:\n\n' + err.message +
          '\n\nPastikan:\n' +
          '• Kamera diizinkan di browser\n' +
          '• Tidak ada aplikasi lain yang pakai kamera\n' +
          '• Pakai Chrome/Edge browser');
  }
});

// ==================== WEBCAM STOP ====================
stopBtn.addEventListener('click', () => {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  if (detectionInterval) {
    clearTimeout(detectionInterval);
    detectionInterval = null;
  }
  isDetecting = false;
  isDetectionInFlight = false;
  detectionHistory = [];

  // Reset display
  annotatedImg.style.display = 'none';
  annotatedImg.src = '';
  clearPoseOverlay();
  keypointDetails.innerHTML = '<p class="empty-state">Confidence keypoint akan tampil saat deteksi berjalan</p>';
  statusOverlay.textContent = 'Deteksi dihentikan. Klik START untuk mulai lagi.';

  startBtn.disabled = false;
  stopBtn.disabled = true;
});

// ==================== CAPTURE & DETECT ====================
function scheduleDetection(delay = parseInt(intervalSelect.value)) {
  if (!isDetecting) return;
  clearTimeout(detectionInterval);
  detectionInterval = setTimeout(detectFrame, delay);
}

async function detectFrame() {
  if (!video.videoWidth || !isDetecting || isDetectionInFlight) return;
  isDetectionInFlight = true;

  // Kirim frame lebih kecil agar inferensi dan transfer tidak menahan video live.
  const maxWidth = 480;
  const scale = Math.min(1, maxWidth / video.videoWidth);
  captureCanvas.width = Math.round(video.videoWidth * scale);
  captureCanvas.height = Math.round(video.videoHeight * scale);
  captureCtx.clearRect(0, 0, captureCanvas.width, captureCanvas.height);
  captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

  const imageData = captureCanvas.toDataURL('image/jpeg', 0.55);

  try {
    const res = await fetch(API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image: imageData,
        conf: parseFloat(confSlider.value),
        annotated: false,
        flip_check: true
      })
    });

    const data = await res.json();
    if (data.success) {
      annotatedImg.style.display = 'none';
      const smoothedPosture = smoothPosture(data.posture);
      drawPoseOverlay(data.detection, smoothedPosture);
      updateKeypointDetails(data.detection);
      updateUI(smoothedPosture);
    }
  } catch (err) {
    console.error('Detection error:', err);
    statusOverlay.innerHTML = `${icon('alert')} Server error: ${err.message}`;
  } finally {
    isDetectionInFlight = false;
    scheduleDetection();
  }
}

function clearPoseOverlay() {
  poseCtx.clearRect(0, 0, poseOverlay.width, poseOverlay.height);
}

function shouldShowKeypointConfidence() {
  return showKeypointConfidence.value === '1';
}

function syncKeypointConfidencePanel() {
  keypointConfidencePanel.style.display = shouldShowKeypointConfidence() ? 'block' : 'none';
}

function drawPoseOverlay(detection, posture = null) {
  if (!detection || !detection.image_size) {
    clearPoseOverlay();
    return;
  }

  poseOverlay.width = detection.image_size.width;
  poseOverlay.height = detection.image_size.height;
  poseCtx.clearRect(0, 0, poseOverlay.width, poseOverlay.height);

  if (detection.box) {
    const [x1, y1, x2, y2] = detection.box;
    poseCtx.strokeStyle = '#22d3ee';
    poseCtx.lineWidth = 3;
    poseCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const displayClass = posture && ['good', 'bad'].includes(posture.overall_status)
      ? posture.class
      : detection.class_name;
    const label = `${displayClass || ''}${detection.confidence ? ' ' + detection.confidence : ''}`.trim();
    if (label) {
      poseCtx.font = '18px Segoe UI, sans-serif';
      const labelWidth = poseCtx.measureText(label).width + 14;
      const labelY = Math.max(6, y1 - 28);
      poseCtx.fillStyle = 'rgba(34, 211, 238, 0.9)';
      poseCtx.fillRect(x1, labelY, labelWidth, 24);
      poseCtx.fillStyle = '#0f172a';
      poseCtx.fillText(label, x1 + 7, labelY + 18);
    }
  }

  const points = detection.keypoints || [];
  const visible = (index) => points[index] && points[index][2] >= MIN_KEYPOINT_VISIBILITY;
  const drawLine = (a, b) => {
    if (!visible(a) || !visible(b)) return;
    poseCtx.beginPath();
    poseCtx.moveTo(points[a][0], points[a][1]);
    poseCtx.lineTo(points[b][0], points[b][1]);
    poseCtx.strokeStyle = '#a3e635';
    poseCtx.lineWidth = 4;
    poseCtx.stroke();
  };

  drawLine(2, 1); // kepala/leher -> bahu
  drawLine(1, 3); // bahu -> punggung
  drawLine(3, 0); // punggung -> punggung bawah

  points.forEach((point, index) => {
    if (!point || point.length < 2) return;
    const confidence = point[2] || 0;
    if (confidence <= 0.01) return;
    const isConfident = confidence >= MIN_KEYPOINT_VISIBILITY;
    poseCtx.beginPath();
    poseCtx.arc(point[0], point[1], isConfident ? 6 : 4, 0, Math.PI * 2);
    poseCtx.fillStyle = isConfident ? '#facc15' : '#94a3b8';
    poseCtx.fill();
    poseCtx.lineWidth = 2;
    poseCtx.strokeStyle = '#1e293b';
    poseCtx.stroke();

    const pointLabel = shouldShowKeypointConfidence() ? `${index}:${confidence.toFixed(2)}` : String(index);
    poseCtx.font = '13px Segoe UI, sans-serif';
    const labelWidth = poseCtx.measureText(pointLabel).width + 8;
    const labelX = point[0] + 8;
    const labelY = point[1] - 22;
    poseCtx.fillStyle = 'rgba(15, 23, 42, 0.78)';
    poseCtx.fillRect(labelX - 3, labelY + 4, labelWidth, 18);
    poseCtx.fillStyle = isConfident ? '#facc15' : '#cbd5e1';
    poseCtx.fillText(pointLabel, labelX, labelY + 18);
  });
}

function smoothPosture(posture) {
  if (!posture || !['good', 'bad'].includes(posture.overall_status)) {
    detectionHistory = [];
    return posture;
  }

  detectionHistory.push(posture.overall_status);
  if (detectionHistory.length > SMOOTHING_WINDOW) {
    detectionHistory.shift();
  }

  const counts = detectionHistory.reduce((acc, status) => {
    acc[status] = (acc[status] || 0) + 1;
    return acc;
  }, { good: 0, bad: 0 });

  let smoothedStatus = posture.overall_status;
  if (counts.good > counts.bad) smoothedStatus = 'good';
  if (counts.bad > counts.good) smoothedStatus = 'bad';

  const smoothedClass = smoothedStatus === 'good' ? 'Good' : 'Bad';
  const stableCount = counts[smoothedStatus];
  const stableText = `${stableCount}/${detectionHistory.length} frame`;
  const baseFeedback = smoothedStatus === 'good'
    ? 'Postur baik terdeteksi oleh model'
    : 'Postur buruk terdeteksi oleh model';

  return {
    ...posture,
    class: smoothedClass,
    overall_status: smoothedStatus,
    feedback: `${baseFeedback} | Stabil ${stableText}`,
    smoothing: {
      window: SMOOTHING_WINDOW,
      history_size: detectionHistory.length,
      stable_count: stableCount
    }
  };
}

function updateKeypointDetails(detection) {
  syncKeypointConfidencePanel();
  if (!shouldShowKeypointConfidence()) return;

  if (!detection || !Array.isArray(detection.keypoints) || detection.keypoints.length === 0) {
    keypointDetails.innerHTML = '<p class="empty-state">Keypoint belum terdeteksi</p>';
    return;
  }

  const names = ['0 Back bawah', '1 Bahu', '2 Kepala/Leher', '3 Punggung'];
  const html = detection.keypoints.map((point, index) => {
    const confidence = point && point.length >= 3 ? point[2] : 0;
    const cls = confidence >= MIN_KEYPOINT_VISIBILITY ? 'good' : 'low';
    const label = confidence >= MIN_KEYPOINT_VISIBILITY ? 'cukup jelas' : 'rendah';
    return `
      <div class="keypoint-item ${cls}">
        <span class="keypoint-name">${names[index] || `Keypoint ${index}`}</span>
        <span class="keypoint-confidence">${confidence.toFixed(2)} • ${label}</span>
      </div>
    `;
  }).join('');

  keypointDetails.innerHTML = `<div class="keypoint-grid">${html}</div>`;
}

// ==================== UPDATE UI ====================
function updateUI(posture) {
  const cls = posture.class;
  const overall = posture.overall_status;
  const feedback = posture.feedback || '-';
  const angles = posture.angles || {};

  // Update status box
  postureStatus.className = 'posture-status ' + overall;
  let statusLabel;
  if (overall === 'good') {
    statusLabel = 'POSTUR BAIK';
    postureStatus.innerHTML = `${icon('check')} ${statusLabel}`;
    stats.total++;
    stats.good++;
  } else if (overall === 'bad') {
    statusLabel = 'POSTUR BURUK';
    postureStatus.innerHTML = `${icon('x')} ${statusLabel}`;
    stats.total++;
    stats.bad++;
  } else {
    statusLabel = cls.toUpperCase();
    postureStatus.textContent = statusLabel;
  }
  statusOverlay.innerHTML = `${icon('live')} LIVE - Model: ${cls} - Status: ${statusLabel}`;

  postureFeedback.innerHTML = `${icon('message')} ${feedback}`;

  // Update angle details
  if (Object.keys(angles).length > 0) {
    let html = '';
    Object.entries(angles).forEach(([key, data]) => {
      const config = data.config;
      html += `
        <div class="angle-card measured">
          <div class="angle-header">
            <span class="angle-name">${icon('ruler')} ${config.name}</span>
            <span class="angle-value measured">${data.value}°</span>
          </div>
          <div class="angle-range"><strong>Range ergonomis:</strong> ${config.optimal_range}</div>
        </div>
      `;
    });
    angleDetails.innerHTML = html;
  } else {
    angleDetails.innerHTML = '<p class="empty-state">Tidak ada sudut terdeteksi</p>';
  }

  updateStats();
}

function updateStats() {
  document.getElementById('statTotal').textContent = stats.total;
  document.getElementById('statGood').textContent = stats.good;
  document.getElementById('statBad').textContent = stats.bad;
}

// ==================== UPLOAD FILE ====================
async function handleFileUpload(e) {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = async (event) => {
    const imageData = event.target.result;
    const resultDiv = document.getElementById('uploadResult');
    resultDiv.innerHTML = '<p class="loading-message">Menganalisis postur...</p>';

    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: imageData, conf: parseFloat(confSlider.value), annotated: true })
      });

      const data = await res.json();
      if (data.success) {
        const overall = data.posture.overall_status;
        const statusClass = overall === 'good' ? 'good' : overall === 'bad' ? 'bad' : 'neutral';
        let statusText;
        if (overall === 'good') statusText = `${icon('check')} POSTUR BAIK`;
        else if (overall === 'bad') statusText = `${icon('x')} POSTUR BURUK`;
        else statusText = data.posture.class.toUpperCase();

        let html = data.annotated_image ? `<img src="${data.annotated_image}" alt="Hasil Deteksi" />` : '';
        html += `<div class="posture-status ${statusClass} upload-status">${statusText}</div>`;
        html += `<div class="feedback upload-feedback">${icon('message')} ${data.posture.feedback}</div>`;

        if (data.posture.angles && Object.keys(data.posture.angles).length > 0) {
          html += `<h3>${icon('ruler')} Detail Sudut</h3>`;
          Object.entries(data.posture.angles).forEach(([key, ang]) => {
            const config = ang.config;
            html += `
              <div class="angle-card measured">
                <div class="angle-header">
                  <span class="angle-name">${icon('ruler')} ${config.name}</span>
                  <span class="angle-value measured">${ang.value}°</span>
                </div>
                <div class="angle-range">Range ergonomis: ${config.optimal_range}</div>
              </div>
            `;
          });
        }

        resultDiv.innerHTML = html;
      } else {
        resultDiv.innerHTML = `<p class="error-message">${icon('x')} Error: ${data.error}</p>`;
      }
    } catch (err) {
      resultDiv.innerHTML = `<p class="error-message">${icon('x')} Error: ${err.message}</p>`;
    }
  };
  reader.readAsDataURL(file);
}

// ==================== LOAD RANGE TABLE ====================
async function loadRangeTable() {
  try {
    const res = await fetch(RANGES_URL);
    angleRanges = await res.json();

    let html = `<table>
      <thead>
        <tr>
          <th>Sudut Tubuh</th>
          <th>Cara Ukur</th>
          <th>Ergonomis</th>
          <th>Peringatan</th>
          <th>Buruk</th>
        </tr>
      </thead>
      <tbody>`;

    for (const [key, config] of Object.entries(angleRanges)) {
      let ergonomis, peringatan, buruk;

      if ('good_min' in config && 'good_max' in config) {
        ergonomis = `${config.good_min}° – ${config.good_max}°`;
        peringatan = `${config.good_min - config.warning_offset}°–${config.good_min}° atau ${config.good_max}°–${config.good_max + config.warning_offset}°`;
        buruk = `< ${config.good_min - config.warning_offset}° atau > ${config.good_max + config.warning_offset}°`;
      } else {
        ergonomis = `0° – ${config.good_max}°`;
        peringatan = `${config.good_max}° – ${config.warning_max}°`;
        buruk = `> ${config.warning_max}°`;
      }

      html += `<tr>
        <td><strong>${config.name}</strong></td>
        <td>${config.description}</td>
        <td>${ergonomis}</td>
        <td>${peringatan}</td>
        <td>${buruk}</td>
      </tr>`;
    }

    html += '</tbody></table>';
    document.getElementById('rangeTable').innerHTML = html;
  } catch (err) {
    console.error('Load ranges error:', err);
    document.getElementById('rangeTable').innerHTML = `<p class="error-message">${icon('x')} Gagal memuat tabel</p>`;
  }
}
