const canvas = document.getElementById('pong-canvas');
const ctx = canvas.getContext('2d');

const modeSelect = document.getElementById('mode-select');
const difficultySelect = document.getElementById('difficulty-select');
const difficultyGroup = document.getElementById('difficulty-group');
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

const WIDTH = canvas.width;
const HEIGHT = canvas.height;
const WIN_SCORE = 7;

const PADDLE_WIDTH = 14;
const PADDLE_HEIGHT = 96;
const PADDLE_MARGIN = 24;
const PADDLE_SPEED = 460;

const BALL_RADIUS = 9;
const BALL_BASE_SPEED = 430;
const BALL_MAX_SPEED = 780;
const BALL_SPEED_INCREMENT = 26;

const AI_SETTINGS = {
  easy: { maxSpeed: 290, deadzone: 24 },
  normal: { maxSpeed: 390, deadzone: 14 },
  hard: { maxSpeed: 500, deadzone: 6 },
};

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

const state = {
  mode: '1p',
  difficulty: 'normal',
  status: 'ready', // 'ready' | 'playing' | 'paused' | 'gameover'
  leftScore: 0,
  rightScore: 0,
  servePauseTimer: 0,
  particles: [],
  leftPaddle: {
    x: PADDLE_MARGIN,
    y: (HEIGHT - PADDLE_HEIGHT) / 2,
    vy: 0,
  },
  rightPaddle: {
    x: WIDTH - PADDLE_MARGIN - PADDLE_WIDTH,
    y: (HEIGHT - PADDLE_HEIGHT) / 2,
    vy: 0,
  },
  ball: {
    x: WIDTH / 2,
    y: HEIGHT / 2,
    vx: BALL_BASE_SPEED,
    vy: 0,
    speed: BALL_BASE_SPEED,
    trail: [],
  },
};

const keys = new Set();

function spawnParticles(x, y, color, count = 10) {
  for (let i = 0; i < count; i += 1) {
    const angle = Math.random() * Math.PI * 2;
    const speed = 70 + Math.random() * 180;
    state.particles.push({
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

function resetBall(direction = 1) {
  const angle = (Math.random() * 0.7 - 0.35); // Entre -20° y +20°
  state.ball.x = WIDTH / 2;
  state.ball.y = HEIGHT / 2;
  state.ball.speed = BALL_BASE_SPEED;
  state.ball.vx = Math.cos(angle) * BALL_BASE_SPEED * direction;
  state.ball.vy = Math.sin(angle) * BALL_BASE_SPEED;
  state.ball.trail = [];
  state.servePauseTimer = 0.45;
}

function updateScoreboard() {
  leftScoreEl.textContent = String(state.leftScore);
  rightScoreEl.textContent = String(state.rightScore);
  leftLabel.textContent = 'JUGADOR 1';
  rightLabel.textContent = state.mode === '1p' ? 'IA' : 'JUGADOR 2';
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
  state.leftScore = 0;
  state.rightScore = 0;
  state.leftPaddle.y = (HEIGHT - PADDLE_HEIGHT) / 2;
  state.rightPaddle.y = (HEIGHT - PADDLE_HEIGHT) / 2;
  state.particles = [];
  resetBall(Math.random() < 0.5 ? 1 : -1);
  updateScoreboard();

  if (autoStart) {
    state.status = 'playing';
    pauseBtn.textContent = 'Pausar';
    hideOverlay();
  } else {
    state.status = 'ready';
    pauseBtn.textContent = 'Pausar';
    const subtitle =
      state.mode === '1p'
        ? 'Usa <strong>W / S</strong>, las flechas <strong>↑ / ↓</strong> o el ratón para mover tu paleta.'
        : 'Jugador 1 usa <strong>W / S</strong> y Jugador 2 usa <strong>↑ / ↓</strong>.';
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

function clampPaddle(paddle) {
  if (paddle.y < 0) paddle.y = 0;
  if (paddle.y > HEIGHT - PADDLE_HEIGHT) {
    paddle.y = HEIGHT - PADDLE_HEIGHT;
  }
}

function updateControlsUI() {
  if (state.mode === '1p') {
    difficultyGroup.style.display = 'flex';
    controlsHint.innerHTML =
      '<strong>1 Jugador:</strong> W/S, ↑/↓ o ratón &nbsp;•&nbsp; <strong>Pausa:</strong> Espacio &nbsp;•&nbsp; <strong>Reiniciar:</strong> R';
  } else {
    difficultyGroup.style.display = 'none';
    controlsHint.innerHTML =
      '<strong>Jugador 1:</strong> W/S &nbsp;•&nbsp; <strong>Jugador 2:</strong> ↑/↓ &nbsp;•&nbsp; <strong>Pausa:</strong> Espacio &nbsp;•&nbsp; <strong>Reiniciar:</strong> R';
  }
  updateScoreboard();
}

function updatePaddles(dt) {
  let leftDir = 0;
  if (keys.has('KeyW') || (state.mode === '1p' && keys.has('ArrowUp'))) leftDir -= 1;
  if (keys.has('KeyS') || (state.mode === '1p' && keys.has('ArrowDown'))) leftDir += 1;

  state.leftPaddle.vy = leftDir * PADDLE_SPEED;
  state.leftPaddle.y += state.leftPaddle.vy * dt;
  clampPaddle(state.leftPaddle);

  if (state.mode === '2p') {
    let rightDir = 0;
    if (keys.has('ArrowUp')) rightDir -= 1;
    if (keys.has('ArrowDown')) rightDir += 1;
    state.rightPaddle.vy = rightDir * PADDLE_SPEED;
    state.rightPaddle.y += state.rightPaddle.vy * dt;
  } else {
    const ai = AI_SETTINGS[state.difficulty];
    const paddleCenter = state.rightPaddle.y + PADDLE_HEIGHT / 2;
    const targetY = state.ball.vx > 0 ? state.ball.y : HEIGHT / 2;
    const diff = targetY - paddleCenter;

    if (Math.abs(diff) > ai.deadzone) {
      const dir = Math.sign(diff);
      const step = Math.min(Math.abs(diff), ai.maxSpeed * dt);
      state.rightPaddle.y += dir * step;
    }
  }

  clampPaddle(state.rightPaddle);
}

function handlePaddleCollision(paddle, isLeft) {
  const ball = state.ball;
  const withinY =
    ball.y + BALL_RADIUS >= paddle.y &&
    ball.y - BALL_RADIUS <= paddle.y + PADDLE_HEIGHT;

  if (!withinY) return false;

  if (isLeft && ball.vx < 0 && ball.x - BALL_RADIUS <= paddle.x + PADDLE_WIDTH && ball.x >= paddle.x) {
    const relativeIntersect = (ball.y - (paddle.y + PADDLE_HEIGHT / 2)) / (PADDLE_HEIGHT / 2);
    const clamped = Math.max(-1, Math.min(1, relativeIntersect));
    const bounceAngle = clamped * (Math.PI / 3.4); // Hasta ~53°

    ball.speed = Math.min(BALL_MAX_SPEED, ball.speed + BALL_SPEED_INCREMENT);
    ball.vx = Math.cos(bounceAngle) * ball.speed;
    ball.vy = Math.sin(bounceAngle) * ball.speed;
    ball.x = paddle.x + PADDLE_WIDTH + BALL_RADIUS;

    spawnParticles(ball.x, ball.y, '#38bdf8', 12);
    playBeep(520, 0.06, 'square', 0.08);
    return true;
  }

  if (!isLeft && ball.vx > 0 && ball.x + BALL_RADIUS >= paddle.x && ball.x <= paddle.x + PADDLE_WIDTH) {
    const relativeIntersect = (ball.y - (paddle.y + PADDLE_HEIGHT / 2)) / (PADDLE_HEIGHT / 2);
    const clamped = Math.max(-1, Math.min(1, relativeIntersect));
    const bounceAngle = clamped * (Math.PI / 3.4);

    ball.speed = Math.min(BALL_MAX_SPEED, ball.speed + BALL_SPEED_INCREMENT);
    ball.vx = -Math.cos(bounceAngle) * ball.speed;
    ball.vy = Math.sin(bounceAngle) * ball.speed;
    ball.x = paddle.x - BALL_RADIUS;

    spawnParticles(ball.x, ball.y, '#fbbf24', 12);
    playBeep(440, 0.06, 'square', 0.08);
    return true;
  }

  return false;
}

function updateParticles(dt) {
  for (let i = state.particles.length - 1; i >= 0; i -= 1) {
    const p = state.particles[i];
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    p.life -= dt;
    if (p.life <= 0) {
      state.particles.splice(i, 1);
    }
  }
}

function update(dt) {
  updateParticles(dt);

  if (state.status !== 'playing') return;

  updatePaddles(dt);

  if (state.servePauseTimer > 0) {
    state.servePauseTimer -= dt;
    return;
  }

  const ball = state.ball;
  ball.trail.push({ x: ball.x, y: ball.y });
  if (ball.trail.length > 8) ball.trail.shift();

  ball.x += ball.vx * dt;
  ball.y += ball.vy * dt;

  // Rebote en bordes superior e inferior
  if (ball.y - BALL_RADIUS <= 0) {
    ball.y = BALL_RADIUS;
    ball.vy = Math.abs(ball.vy);
    playBeep(320, 0.04, 'triangle', 0.07);
  } else if (ball.y + BALL_RADIUS >= HEIGHT) {
    ball.y = HEIGHT - BALL_RADIUS;
    ball.vy = -Math.abs(ball.vy);
    playBeep(320, 0.04, 'triangle', 0.07);
  }

  // Colisión con paletas
  handlePaddleCollision(state.leftPaddle, true);
  handlePaddleCollision(state.rightPaddle, false);

  // Puntos
  if (ball.x + BALL_RADIUS < 0) {
    state.rightScore += 1;
    updateScoreboard();
    playBeep(220, 0.18, 'sawtooth', 0.09);

    if (state.rightScore >= WIN_SCORE) {
      state.status = 'gameover';
      const winner = state.mode === '1p' ? 'La IA ganó la partida' : '¡Ganó el Jugador 2!';
      showOverlay(winner, `Marcador final: ${state.leftScore} - ${state.rightScore}`, 'Jugar de nuevo');
      return;
    }

    resetBall(-1);
  } else if (ball.x - BALL_RADIUS > WIDTH) {
    state.leftScore += 1;
    updateScoreboard();
    playBeep(660, 0.16, 'triangle', 0.1);

    if (state.leftScore >= WIN_SCORE) {
      state.status = 'gameover';
      const winner = state.mode === '1p' ? '¡Ganaste la partida!' : '¡Ganó el Jugador 1!';
      showOverlay(winner, `Marcador final: ${state.leftScore} - ${state.rightScore}`, 'Jugar de nuevo');
      return;
    }

    resetBall(1);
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
  state.particles.forEach((p) => {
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
  updateControlsUI();
  resetGame(false);
});

difficultySelect.addEventListener('change', () => {
  state.difficulty = difficultySelect.value;
});

updateControlsUI();
resetGame(false);
requestAnimationFrame(loop);
