import { ACTION_NAMES, QNetwork, selectGreedyAction } from './ai-agent.js';
import {
  BALL_RADIUS,
  clampPaddle,
  createGameState,
  HEIGHT,
  PADDLE_HEIGHT,
  PADDLE_WIDTH,
  resetMatch,
  stepPhysics,
  WIDTH,
} from './physics.js';

const canvas = document.getElementById('pong-canvas');
const ctx = canvas.getContext('2d');

const modeSelect = document.getElementById('mode-select');
const difficultySelect = document.getElementById('difficulty-select');
const difficultyGroup = document.getElementById('difficulty-group');
const difficultyLabel = document.getElementById('difficulty-label');
const soundBtn = document.getElementById('sound-btn');
const pauseBtn = document.getElementById('pause-btn');
const restartBtn = document.getElementById('restart-btn');
const startBtn = document.getElementById('start-btn');

const leftLabel = document.getElementById('left-label');
const rightLabel = document.getElementById('right-label');
const leftScoreEl = document.getElementById('left-score');
const rightScoreEl = document.getElementById('right-score');
const controlsHint = document.getElementById('controls-hint');

const overlay = document.getElementById('overlay');
const overlayTitle = document.getElementById('overlay-title');
const overlaySubtitle = document.getElementById('overlay-subtitle');

const aiTelemetryEl = document.getElementById('ai-telemetry');
const aiStatusBadge = document.getElementById('ai-status-badge');
const aiActionLabel = document.getElementById('ai-action-label');
const qValueEls = [
  document.getElementById('q-val-0'),
  document.getElementById('q-val-1'),
  document.getElementById('q-val-2'),
];
const qItemEls = Array.from(document.querySelectorAll('.q-item'));

let audioCtx = null;
let soundEnabled = true;

function playBeep(frequency, duration = 0.07, type = 'square', volume = 0.08) {
  if (!soundEnabled) return;
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(frequency, audioCtx.currentTime);
    gain.gain.setValueAtTime(volume, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + duration);
  } catch {
    // Ignorar si el navegador bloquea el audio antes de interactuar
  }
}

const state = createGameState({ mode: modeSelect.value, difficulty: difficultySelect.value });
let particles = [];
const keys = new Set();

// Trained DQN model state (decides at 30 Hz to match training frameSkip=2 at 60 FPS)
const AI_DECISION_INTERVAL = 1 / 30;
let trainedNetwork = null;
let trainedMetadata = null;
let aiLoadFailed = false;
let aiDecisionTimer = 0;
let cachedRightDecision = { actionIndex: 1, dir: 0, qValues: [0, 0, 0] };
let cachedLeftDecision = { actionIndex: 1, dir: 0, qValues: [0, 0, 0] };

async function loadTrainedModel() {
  try {
    const res = await fetch('/ai-model.json', { cache: 'no-store' });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const json = await res.json();
    trainedNetwork = QNetwork.fromJSON(json);
    trainedMetadata = json.metadata || null;
    aiLoadFailed = false;
    updateTelemetryBanner();
  } catch (err) {
    aiLoadFailed = true;
    aiStatusBadge.textContent = `No se pudo cargar /ai-model.json (${err.message}). Ejecuta "npm run train".`;
    aiStatusBadge.classList.add('error');
  }
}

function updateTelemetryBanner() {
  if (aiLoadFailed) return;
  if (!trainedNetwork) {
    aiStatusBadge.textContent = 'Cargando modelo DQN...';
    aiStatusBadge.classList.remove('error');
    return;
  }

  const arch = trainedNetwork.layerSizes.join('→');
  const hardBench = trainedMetadata?.benchmark?.find((b) => b.difficulty === 'hard');
  const hardText = hardBench ? ` • vs Difícil: ${(hardBench.winRate * 100).toFixed(1)}%` : '';
  aiStatusBadge.textContent = `Red Neuronal DQN (${arch})${hardText}`;
  aiStatusBadge.classList.remove('error');
}

function renderTelemetryDecision(decision) {
  if (!decision) return;
  aiActionLabel.textContent = ACTION_NAMES[decision.actionIndex] ?? '—';
  for (let i = 0; i < 3; i += 1) {
    qValueEls[i].textContent = Number(decision.qValues[i] || 0).toFixed(2);
    qItemEls[i].classList.toggle('active', i === decision.actionIndex);
  }
}

function isTrainedRightActive() {
  return state.mode === 'ai-vs-ai' || (state.mode === '1p' && state.difficulty === 'trained');
}

function spawnParticles(x, y, color, count = 10) {
  for (let i = 0; i < count; i += 1) {
    const angle = Math.random() * Math.PI * 2;
    const speed = 70 + Math.random() * 180;
    particles.push({
      x,
      y,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed,
      life: 0.35 + Math.random() * 0.2,
      maxLife: 0.55,
      color,
      size: 2 + Math.random() * 3,
    });
  }
}

function getOpponentName(diff) {
  switch (diff) {
    case 'easy':
      return 'IA FÁCIL';
    case 'normal':
      return 'IA NORMAL';
    case 'hard':
      return 'IA DIFÍCIL';
    case 'trained':
      return 'IA DQN';
    default:
      return 'IA';
  }
}

function updateScoreboard() {
  leftScoreEl.textContent = String(state.leftScore);
  rightScoreEl.textContent = String(state.rightScore);

  if (state.mode === '1p') {
    leftLabel.textContent = 'JUGADOR 1';
    rightLabel.textContent = getOpponentName(state.difficulty);
  } else if (state.mode === '2p') {
    leftLabel.textContent = 'JUGADOR 1';
    rightLabel.textContent = 'JUGADOR 2';
  } else {
    leftLabel.textContent = getOpponentName(state.difficulty);
    rightLabel.textContent = 'IA DQN';
  }
}

function showOverlay(title, subtitle, buttonLabel) {
  overlayTitle.textContent = title;
  overlaySubtitle.innerHTML = subtitle;
  startBtn.textContent = buttonLabel;
  overlay.classList.remove('hidden');
}

function hideOverlay() {
  overlay.classList.add('hidden');
}

function resetGame(autoStart = false) {
  particles = [];
  aiDecisionTimer = 0;
  cachedRightDecision = { actionIndex: 1, dir: 0, qValues: [0, 0, 0] };
  cachedLeftDecision = { actionIndex: 1, dir: 0, qValues: [0, 0, 0] };
  resetMatch(state, { autoStart });
  updateScoreboard();

  if (autoStart) {
    pauseBtn.textContent = 'Pausar';
    hideOverlay();
  } else {
    pauseBtn.textContent = 'Pausar';
    let subtitle = '';
    if (state.mode === '1p') {
      subtitle = 'Usa <strong>W / S</strong>, las flechas <strong>↑ / ↓</strong> o el ratón para mover tu paleta.';
    } else if (state.mode === '2p') {
      subtitle = 'Jugador 1 usa <strong>W / S</strong> y Jugador 2 usa <strong>↑ / ↓</strong>.';
    } else {
      subtitle = 'Modo demostración: observa a la <strong>IA Entrenada (DQN)</strong> jugar contra el rival seleccionado.';
    }
    showOverlay('¡Listo para jugar!', subtitle, 'Comenzar partida');
  }
}

function togglePause() {
  if (state.status === 'playing') {
    state.status = 'paused';
    pauseBtn.textContent = 'Reanudar';
    showOverlay('Juego en pausa', 'Presiona <strong>Espacio</strong> o haz clic para continuar.', 'Continuar');
  } else if (state.status === 'paused') {
    state.status = 'playing';
    pauseBtn.textContent = 'Pausar';
    hideOverlay();
  }
}

function updateControlsUI() {
  if (state.mode === '1p') {
    difficultyGroup.style.display = 'flex';
    difficultyLabel.textContent = 'Oponente';
    controlsHint.innerHTML =
      '<strong>1 Jugador:</strong> W/S, ↑/↓ o ratón &nbsp;•&nbsp; <strong>Pausa:</strong> Espacio &nbsp;•&nbsp; <strong>Reiniciar:</strong> R';
  } else if (state.mode === '2p') {
    difficultyGroup.style.display = 'none';
    controlsHint.innerHTML =
      '<strong>Jugador 1:</strong> W/S &nbsp;•&nbsp; <strong>Jugador 2:</strong> ↑/↓ &nbsp;•&nbsp; <strong>Pausa:</strong> Espacio &nbsp;•&nbsp; <strong>Reiniciar:</strong> R';
  } else {
    difficultyGroup.style.display = 'flex';
    difficultyLabel.textContent = 'Rival Izq.';
    controlsHint.innerHTML =
      '<strong>Modo Demo:</strong> IA DQN (derecha) vs Rival (izquierda) &nbsp;•&nbsp; <strong>Pausa:</strong> Espacio &nbsp;•&nbsp; <strong>Reiniciar:</strong> R';
  }

  aiTelemetryEl.classList.toggle('hidden', !isTrainedRightActive());
  updateScoreboard();
}

function updateParticles(dt) {
  for (let i = particles.length - 1; i >= 0; i -= 1) {
    const p = particles[i];
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    p.life -= dt;
    if (p.life <= 0) {
      particles.splice(i, 1);
    }
  }
}

function getWinnerMessage(scoredBy) {
  if (state.mode === '1p') {
    if (scoredBy === 'left') return '¡Ganaste la partida!';
    return state.difficulty === 'trained' ? 'La IA DQN ganó la partida' : 'La IA ganó la partida';
  }
  if (state.mode === '2p') {
    return scoredBy === 'left' ? '¡Ganó el Jugador 1!' : '¡Ganó el Jugador 2!';
  }
  return scoredBy === 'right' ? '¡Ganó la IA Entrenada (DQN)!' : `¡Ganó ${getOpponentName(state.difficulty)}!`;
}

function update(dt) {
  updateParticles(dt);

  if (state.status !== 'playing') return;

  let leftDir = 0;
  let rightDir = 0;
  let leftControl = 'manual';
  let rightControl = 'heuristic';
  let leftDifficulty = state.difficulty;
  let rightDifficulty = state.difficulty;

  // Refresh DQN decisions at 30 Hz to match training dynamics
  aiDecisionTimer -= dt;
  if (aiDecisionTimer <= 0 && trainedNetwork) {
    aiDecisionTimer = AI_DECISION_INTERVAL;
    if (isTrainedRightActive()) {
      cachedRightDecision = selectGreedyAction(trainedNetwork, state, 'right');
      renderTelemetryDecision(cachedRightDecision);
    }
    if (state.mode === 'ai-vs-ai' && state.difficulty === 'trained') {
      cachedLeftDecision = selectGreedyAction(trainedNetwork, state, 'left');
    }
  }

  if (state.mode === '1p') {
    if (keys.has('KeyW') || keys.has('ArrowUp')) leftDir -= 1;
    if (keys.has('KeyS') || keys.has('ArrowDown')) leftDir += 1;
    leftControl = 'manual';

    if (state.difficulty === 'trained' && trainedNetwork) {
      rightControl = 'manual';
      rightDir = cachedRightDecision.dir;
    } else {
      rightControl = 'heuristic';
      rightDifficulty = state.difficulty === 'trained' ? 'hard' : state.difficulty;
    }
  } else if (state.mode === '2p') {
    if (keys.has('KeyW')) leftDir -= 1;
    if (keys.has('KeyS')) leftDir += 1;
    if (keys.has('ArrowUp')) rightDir -= 1;
    if (keys.has('ArrowDown')) rightDir += 1;
    leftControl = 'manual';
    rightControl = 'manual';
  } else {
    // ai-vs-ai demo mode
    if (state.difficulty === 'trained' && trainedNetwork) {
      leftControl = 'manual';
      leftDir = cachedLeftDecision.dir;
    } else {
      leftControl = 'heuristic';
      leftDifficulty = state.difficulty === 'trained' ? 'hard' : state.difficulty;
    }

    if (trainedNetwork) {
      rightControl = 'manual';
      rightDir = cachedRightDecision.dir;
    } else {
      rightControl = 'heuristic';
      rightDifficulty = 'hard';
    }
  }

  const events = stepPhysics(state, dt, {
    leftDir,
    rightDir,
    leftControl,
    rightControl,
    leftDifficulty,
    rightDifficulty,
    recordTrail: true,
  });

  if (events.wallBounce) {
    playBeep(320, 0.04, 'triangle', 0.07);
  }
  if (events.hitLeft && events.hitPos) {
    spawnParticles(events.hitPos.x, events.hitPos.y, '#38bdf8', 12);
    playBeep(520, 0.06, 'square', 0.08);
  }
  if (events.hitRight && events.hitPos) {
    spawnParticles(events.hitPos.x, events.hitPos.y, '#fbbf24', 12);
    playBeep(440, 0.06, 'square', 0.08);
  }

  if (events.scoredBy) {
    updateScoreboard();
    if (events.scoredBy === 'right') {
      playBeep(220, 0.18, 'sawtooth', 0.09);
    } else {
      playBeep(660, 0.16, 'triangle', 0.1);
    }

    if (events.gameOver) {
      const winner = getWinnerMessage(events.scoredBy);
      showOverlay(winner, `Marcador final: ${state.leftScore} - ${state.rightScore}`, 'Jugar de nuevo');
    }
  }
}

function draw() {
  // Fondo
  ctx.fillStyle = '#060a14';
  ctx.fillRect(0, 0, WIDTH, HEIGHT);

  // Línea central punteada
  ctx.save();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
  ctx.lineWidth = 4;
  ctx.setLineDash([12, 14]);
  ctx.beginPath();
  ctx.moveTo(WIDTH / 2, 14);
  ctx.lineTo(WIDTH / 2, HEIGHT - 14);
  ctx.stroke();
  ctx.restore();

  // Círculo central sutil
  ctx.save();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(WIDTH / 2, HEIGHT / 2, 64, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Estela de la pelota
  state.ball.trail.forEach((pos, idx) => {
    const alpha = ((idx + 1) / state.ball.trail.length) * 0.28;
    const radius = BALL_RADIUS * ((idx + 1) / state.ball.trail.length);
    ctx.fillStyle = `rgba(255, 255, 255, ${alpha})`;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
    ctx.fill();
  });

  // Paleta izquierda
  ctx.save();
  ctx.shadowColor = '#38bdf8';
  ctx.shadowBlur = 14;
  ctx.fillStyle = '#38bdf8';
  ctx.beginPath();
  ctx.roundRect(state.leftPaddle.x, state.leftPaddle.y, PADDLE_WIDTH, PADDLE_HEIGHT, 7);
  ctx.fill();
  ctx.restore();

  // Paleta derecha
  ctx.save();
  ctx.shadowColor = '#fbbf24';
  ctx.shadowBlur = 14;
  ctx.fillStyle = '#fbbf24';
  ctx.beginPath();
  ctx.roundRect(state.rightPaddle.x, state.rightPaddle.y, PADDLE_WIDTH, PADDLE_HEIGHT, 7);
  ctx.fill();
  ctx.restore();

  // Pelota
  ctx.save();
  ctx.shadowColor = '#ffffff';
  ctx.shadowBlur = 14;
  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(state.ball.x, state.ball.y, BALL_RADIUS, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Partículas
  particles.forEach((p) => {
    const alpha = Math.max(0, p.life / p.maxLife);
    ctx.globalAlpha = alpha;
    ctx.fillStyle = p.color;
    ctx.fillRect(p.x - p.size / 2, p.y - p.size / 2, p.size, p.size);
  });
  ctx.globalAlpha = 1;
}

let lastTime = performance.now();
function loop(now) {
  const dt = Math.min(0.033, (now - lastTime) / 1000);
  lastTime = now;

  update(dt);
  draw();
  requestAnimationFrame(loop);
}

// Eventos de teclado
window.addEventListener('keydown', (e) => {
  if (['ArrowUp', 'ArrowDown', 'Space'].includes(e.code)) {
    e.preventDefault();
  }

  keys.add(e.code);

  if (e.code === 'Space') {
    if (state.status === 'ready' || state.status === 'gameover') {
      resetGame(true);
    } else {
      togglePause();
    }
  } else if (e.code === 'KeyR') {
    resetGame(true);
  }
});

window.addEventListener('keyup', (e) => {
  keys.delete(e.code);
});

// Control con ratón o pantalla táctil en modo 1 jugador
function moveLeftPaddleToPointer(clientY) {
  if (state.mode !== '1p' || state.status !== 'playing') return;
  const rect = canvas.getBoundingClientRect();
  const scaleY = HEIGHT / rect.height;
  const canvasY = (clientY - rect.top) * scaleY;
  state.leftPaddle.y = canvasY - PADDLE_HEIGHT / 2;
  clampPaddle(state.leftPaddle);
}

canvas.addEventListener('mousemove', (e) => {
  moveLeftPaddleToPointer(e.clientY);
});

canvas.addEventListener(
  'touchmove',
  (e) => {
    if (e.touches.length > 0) {
      e.preventDefault();
      moveLeftPaddleToPointer(e.touches[0].clientY);
    }
  },
  { passive: false }
);

// Botones y selectores
startBtn.addEventListener('click', () => {
  if (state.status === 'paused') {
    togglePause();
  } else {
    resetGame(true);
  }
});

pauseBtn.addEventListener('click', () => {
  togglePause();
});

restartBtn.addEventListener('click', () => {
  resetGame(true);
});

soundBtn.addEventListener('click', () => {
  soundEnabled = !soundEnabled;
  soundBtn.textContent = soundEnabled ? 'Sonido: ON' : 'Sonido: OFF';
  soundBtn.setAttribute('aria-pressed', String(soundEnabled));
});

modeSelect.addEventListener('change', () => {
  state.mode = modeSelect.value;
  if (state.mode === 'ai-vs-ai' && state.difficulty === 'trained') {
    difficultySelect.value = 'hard';
    state.difficulty = 'hard';
  }
  updateControlsUI();
  resetGame(false);
});

difficultySelect.addEventListener('change', () => {
  state.difficulty = difficultySelect.value;
  updateControlsUI();
});

updateControlsUI();
resetGame(false);
loadTrainedModel();
requestAnimationFrame(loop);
