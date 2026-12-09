import { buildObservation, selectGreedyAction } from '../public/ai-agent.js';
import {
  createGameState,
  HEIGHT,
  PADDLE_HEIGHT,
  resetBall,
  resetMatch,
  stepPhysics,
} from '../public/physics.js';

export const FIXED_DT = 1 / 60;

/**
 * Headless Pong RL environment wrapping the exact browser physics engine.
 * The learning agent controls the right paddle; the left paddle can be
 * controlled by a heuristic difficulty ('easy'|'normal'|'hard') or a QNetwork.
 */
export class PongEnv {
  constructor({
    frameSkip = 2,
    maxSteps = 1800,
    skipServePause = true,
    rng = Math.random,
  } = {}) {
    this.frameSkip = frameSkip;
    this.maxSteps = maxSteps;
    this.skipServePause = skipServePause;
    this.rng = rng;
    this.state = createGameState({ mode: '1p', difficulty: 'normal' });
    this.steps = 0;
  }

  reset({ randomizeServe = true } = {}) {
    resetMatch(this.state, { autoStart: true, rng: this.rng });
    if (!randomizeServe) {
      resetBall(this.state, 1, this.rng);
    }
    if (this.skipServePause) {
      this.state.servePauseTimer = 0;
    }
    this.steps = 0;
    return buildObservation(this.state, 'right');
  }

  /**
   * Step the environment by `frameSkip` physics frames using `actionDir` (-1, 0, +1).
   * `opponent` can be:
   *   { type: 'heuristic', difficulty: 'easy' | 'normal' | 'hard' }
   *   { type: 'network', network: QNetwork }
   */
  step(actionDir, opponent = { type: 'heuristic', difficulty: 'normal' }) {
    this.steps += 1;
    let reward = 0;
    let done = false;
    let hit = false;
    let scoredBy = null;

    let leftControl = 'heuristic';
    let leftDifficulty = opponent.difficulty || 'normal';
    let leftDir = 0;

    if (opponent.type === 'network' && opponent.network) {
      leftControl = 'manual';
      leftDir = selectGreedyAction(opponent.network, this.state, 'left').dir;
    }

    for (let f = 0; f < this.frameSkip; f += 1) {
      if (this.skipServePause && this.state.servePauseTimer > 0) {
        this.state.servePauseTimer = 0;
      }

      const events = stepPhysics(this.state, FIXED_DT, {
        leftDir,
        rightDir: actionDir,
        leftControl,
        rightControl: 'manual',
        leftDifficulty,
        recordTrail: false,
        winScore: 1, // Single-point episode boundary prevents ball-teleport transitions
        rng: this.rng,
      });

      if (events.hitRight) {
        reward += 1.0;
        hit = true;
      }

      if (events.scoredBy === 'right') {
        reward += 5.0;
        scoredBy = 'right';
        done = true;
        break;
      }

      if (events.scoredBy === 'left') {
        reward -= 5.0;
        scoredBy = 'left';
        done = true;
        break;
      }
    }

    // Small dense shaping to accelerate early tracking convergence
    if (!done) {
      const myCenterY = this.state.rightPaddle.y + PADDLE_HEIGHT / 2;
      if (this.state.ball.vx > 0) {
        reward -= 0.015 * (Math.abs(this.state.ball.y - myCenterY) / HEIGHT);
      } else {
        reward -= 0.004 * (Math.abs(HEIGHT / 2 - myCenterY) / HEIGHT);
      }
    }

    if (this.steps >= this.maxSteps) {
      done = true;
    }

    const nextObs = buildObservation(this.state, 'right');
    return { obs: nextObs, reward, done, info: { hit, scoredBy } };
  }
}
