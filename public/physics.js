/**
 * Shared deterministic Pong physics and rule engine.
 * Used identically by both the browser game (public/game.js) and the
 * headless Node.js Reinforcement Learning trainer (ai/train.js).
 */

export const WIDTH = 900;
export const HEIGHT = 540;
export const WIN_SCORE = 7;

export const PADDLE_WIDTH = 14;
export const PADDLE_HEIGHT = 96;
export const PADDLE_MARGIN = 24;
export const PADDLE_SPEED = 460;

export const BALL_RADIUS = 9;
export const BALL_BASE_SPEED = 430;
export const BALL_MAX_SPEED = 780;
export const BALL_SPEED_INCREMENT = 26;

export const SERVE_PAUSE_SECONDS = 0.45;
export const MAX_BOUNCE_ANGLE = Math.PI / 3.4; // ~53 deg

export const AI_SETTINGS = {
  easy: { maxSpeed: 290, deadzone: 24 },
  normal: { maxSpeed: 390, deadzone: 14 },
  hard: { maxSpeed: 500, deadzone: 6 },
};

/**
 * Create a fresh Pong match state.
 */
export function createGameState({ mode = '1p', difficulty = 'normal' } = {}) {
  const state = {
    mode,
    difficulty,
    status: 'ready', // 'ready' | 'playing' | 'paused' | 'gameover'
    leftScore: 0,
    rightScore: 0,
    servePauseTimer: 0,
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
  resetBall(state, 1);
  return state;
}

/**
 * Clamp a paddle inside vertical arena bounds.
 */
export function clampPaddle(paddle) {
  if (paddle.y < 0) paddle.y = 0;
  if (paddle.y > HEIGHT - PADDLE_HEIGHT) {
    paddle.y = HEIGHT - PADDLE_HEIGHT;
  }
}

/**
 * Reset the ball to the center with a randomized serve angle in [-20°, +20°].
 */
export function resetBall(state, direction = 1, rng = Math.random) {
  const angle = rng() * 0.7 - 0.35;
  state.ball.x = WIDTH / 2;
  state.ball.y = HEIGHT / 2;
  state.ball.speed = BALL_BASE_SPEED;
  state.ball.vx = Math.cos(angle) * BALL_BASE_SPEED * direction;
  state.ball.vy = Math.sin(angle) * BALL_BASE_SPEED;
  state.ball.trail = [];
  state.servePauseTimer = SERVE_PAUSE_SECONDS;
}

/**
 * Reset scores, paddles, and serve state for a new match.
 */
export function resetMatch(state, { autoStart = false, rng = Math.random } = {}) {
  state.leftScore = 0;
  state.rightScore = 0;
  state.leftPaddle.y = (HEIGHT - PADDLE_HEIGHT) / 2;
  state.leftPaddle.vy = 0;
  state.rightPaddle.y = (HEIGHT - PADDLE_HEIGHT) / 2;
  state.rightPaddle.vy = 0;
  resetBall(state, rng() < 0.5 ? 1 : -1, rng);
  state.status = autoStart ? 'playing' : 'ready';
}

/**
 * Move a paddle using the built-in heuristic (rule-based) AI.
 */
export function stepHeuristicPaddle(state, side, difficulty, dt) {
  const ai = AI_SETTINGS[difficulty] || AI_SETTINGS.normal;
  const isRight = side === 'right';
  const paddle = isRight ? state.rightPaddle : state.leftPaddle;
  const paddleCenter = paddle.y + PADDLE_HEIGHT / 2;
  const ballApproaching = isRight ? state.ball.vx > 0 : state.ball.vx < 0;
  const targetY = ballApproaching ? state.ball.y : HEIGHT / 2;
  const diff = targetY - paddleCenter;

  if (Math.abs(diff) > ai.deadzone) {
    const dir = Math.sign(diff);
    const step = Math.min(Math.abs(diff), ai.maxSpeed * dt);
    paddle.y += dir * step;
    paddle.vy = (dir * step) / Math.max(dt, 1e-6);
  } else {
    paddle.vy = 0;
  }
  clampPaddle(paddle);
}

function handlePaddleCollision(state, paddle, isLeft) {
  const ball = state.ball;
  const withinY =
    ball.y + BALL_RADIUS >= paddle.y &&
    ball.y - BALL_RADIUS <= paddle.y + PADDLE_HEIGHT;

  if (!withinY) return false;

  if (isLeft && ball.vx < 0 && ball.x - BALL_RADIUS <= paddle.x + PADDLE_WIDTH && ball.x >= paddle.x) {
    const relativeIntersect = (ball.y - (paddle.y + PADDLE_HEIGHT / 2)) / (PADDLE_HEIGHT / 2);
    const clamped = Math.max(-1, Math.min(1, relativeIntersect));
    const bounceAngle = clamped * MAX_BOUNCE_ANGLE;

    ball.speed = Math.min(BALL_MAX_SPEED, ball.speed + BALL_SPEED_INCREMENT);
    ball.vx = Math.cos(bounceAngle) * ball.speed;
    ball.vy = Math.sin(bounceAngle) * ball.speed;
    ball.x = paddle.x + PADDLE_WIDTH + BALL_RADIUS;
    return true;
  }

  if (!isLeft && ball.vx > 0 && ball.x + BALL_RADIUS >= paddle.x && ball.x <= paddle.x + PADDLE_WIDTH) {
    const relativeIntersect = (ball.y - (paddle.y + PADDLE_HEIGHT / 2)) / (PADDLE_HEIGHT / 2);
    const clamped = Math.max(-1, Math.min(1, relativeIntersect));
    const bounceAngle = clamped * MAX_BOUNCE_ANGLE;

    ball.speed = Math.min(BALL_MAX_SPEED, ball.speed + BALL_SPEED_INCREMENT);
    ball.vx = -Math.cos(bounceAngle) * ball.speed;
    ball.vy = Math.sin(bounceAngle) * ball.speed;
    ball.x = paddle.x - BALL_RADIUS;
    return true;
  }

  return false;
}

/**
 * Advance the game simulation by `dt` seconds.
 *
 * Control modes for each paddle:
 *  - 'manual': moves by `leftDir` / `rightDir` (-1, 0, +1) * PADDLE_SPEED
 *  - 'heuristic': moves using `AI_SETTINGS[difficulty]`
 *  - 'external': position already updated externally (e.g. mouse/touch)
 *
 * Returns an event summary for rendering, audio, and RL rewards.
 */
export function stepPhysics(
  state,
  dt,
  {
    leftDir = 0,
    rightDir = 0,
    leftControl = 'manual',
    rightControl = 'heuristic',
    leftDifficulty = state.difficulty,
    rightDifficulty = state.difficulty,
    recordTrail = true,
    winScore = WIN_SCORE,
    rng = Math.random,
  } = {}
) {
  const events = {
    hitLeft: false,
    hitRight: false,
    hitPos: null,
    wallBounce: false,
    scoredBy: null, // 'left' | 'right' | null
    gameOver: false,
  };

  if (state.status !== 'playing') {
    return events;
  }

  if (leftControl === 'manual') {
    state.leftPaddle.vy = leftDir * PADDLE_SPEED;
    state.leftPaddle.y += state.leftPaddle.vy * dt;
    clampPaddle(state.leftPaddle);
  } else if (leftControl === 'heuristic') {
    stepHeuristicPaddle(state, 'left', leftDifficulty, dt);
  }

  if (rightControl === 'manual') {
    state.rightPaddle.vy = rightDir * PADDLE_SPEED;
    state.rightPaddle.y += state.rightPaddle.vy * dt;
    clampPaddle(state.rightPaddle);
  } else if (rightControl === 'heuristic') {
    stepHeuristicPaddle(state, 'right', rightDifficulty, dt);
  }

  if (state.servePauseTimer > 0) {
    state.servePauseTimer -= dt;
    return events;
  }

  const ball = state.ball;
  if (recordTrail) {
    ball.trail.push({ x: ball.x, y: ball.y });
    if (ball.trail.length > 8) ball.trail.shift();
  }

  ball.x += ball.vx * dt;
  ball.y += ball.vy * dt;

  // Top / bottom wall bounce
  if (ball.y - BALL_RADIUS <= 0) {
    ball.y = BALL_RADIUS;
    ball.vy = Math.abs(ball.vy);
    events.wallBounce = true;
  } else if (ball.y + BALL_RADIUS >= HEIGHT) {
    ball.y = HEIGHT - BALL_RADIUS;
    ball.vy = -Math.abs(ball.vy);
    events.wallBounce = true;
  }

  // Paddle collisions
  if (handlePaddleCollision(state, state.leftPaddle, true)) {
    events.hitLeft = true;
    events.hitPos = { x: ball.x, y: ball.y };
  }
  if (handlePaddleCollision(state, state.rightPaddle, false)) {
    events.hitRight = true;
    events.hitPos = { x: ball.x, y: ball.y };
  }

  // Scoring
  if (ball.x + BALL_RADIUS < 0) {
    state.rightScore += 1;
    events.scoredBy = 'right';
    if (state.rightScore >= winScore) {
      state.status = 'gameover';
      events.gameOver = true;
    } else {
      resetBall(state, -1, rng);
    }
  } else if (ball.x - BALL_RADIUS > WIDTH) {
    state.leftScore += 1;
    events.scoredBy = 'left';
    if (state.leftScore >= winScore) {
      state.status = 'gameover';
      events.gameOver = true;
    } else {
      resetBall(state, 1, rng);
    }
  }

  return events;
}
