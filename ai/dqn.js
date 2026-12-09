import { ACTION_DIRS, OBSERVATION_SIZE, QNetwork } from '../public/ai-agent.js';

/**
 * Seeded Mulberry32 PRNG for reproducible training runs.
 */
export function createSeededRng(seed = 42) {
  let a = seed >>> 0;
  return function rng() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Fixed-capacity circular Experience Replay buffer.
 */
export class ReplayBuffer {
  constructor(capacity = 40000) {
    this.capacity = capacity;
    this.buffer = new Array(capacity);
    this.index = 0;
    this.size = 0;
  }

  push(state, action, reward, nextState, done) {
    this.buffer[this.index] = { state, action, reward, nextState, done };
    this.index = (this.index + 1) % this.capacity;
    if (this.size < this.capacity) {
      this.size += 1;
    }
  }

  sample(batchSize, rng = Math.random) {
    const batch = new Array(batchSize);
    for (let i = 0; i < batchSize; i += 1) {
      const idx = Math.floor(rng() * this.size);
      batch[i] = this.buffer[idx];
    }
    return batch;
  }
}

/**
 * Double Deep Q-Network (Double DQN) trainer with:
 *  - Huber (Smooth L1) TD loss
 *  - Adam optimizer
 *  - Global gradient norm clipping
 *  - Soft Polyak target network updates
 */
export class DQNAgent {
  constructor({
    layerSizes = [OBSERVATION_SIZE, 64, 64, ACTION_DIRS.length],
    gamma = 0.99,
    learningRate = 0.001,
    batchSize = 64,
    replayCapacity = 40000,
    tau = 0.01,
    maxGradNorm = 5.0,
    seed = 42,
  } = {}) {
    this.rng = createSeededRng(seed);
    this.gamma = gamma;
    this.learningRate = learningRate;
    this.batchSize = batchSize;
    this.tau = tau;
    this.maxGradNorm = maxGradNorm;

    this.onlineNet = new QNetwork(layerSizes, this.rng);
    this.targetNet = this.onlineNet.clone();
    this.replay = new ReplayBuffer(replayCapacity);

    // Adam moment buffers & gradient accumulators matching onlineNet layers
    this.adamStep = 0;
    this.beta1 = 0.9;
    this.beta2 = 0.999;
    this.adamEps = 1e-8;

    this.optim = this.onlineNet.layers.map((layer) => ({
      mW: new Float64Array(layer.weights.length),
      vW: new Float64Array(layer.weights.length),
      mB: new Float64Array(layer.biases.length),
      vB: new Float64Array(layer.biases.length),
      gradW: new Float64Array(layer.weights.length),
      gradB: new Float64Array(layer.biases.length),
    }));
  }

  act(obs, epsilon = 0) {
    if (this.rng() < epsilon) {
      return Math.floor(this.rng() * ACTION_DIRS.length);
    }
    const qValues = this.onlineNet.predict(obs);
    let bestIdx = 0;
    for (let i = 1; i < qValues.length; i += 1) {
      if (qValues[i] > qValues[bestIdx]) {
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  remember(state, action, reward, nextState, done) {
    this.replay.push(state, action, reward, nextState, done);
  }

  /**
   * Perform one Double DQN mini-batch gradient update.
   * Returns mean Huber loss, or null if buffer has fewer than `batchSize` samples.
   */
  trainStep() {
    if (this.replay.size < this.batchSize) {
      return null;
    }

    const batch = this.replay.sample(this.batchSize, this.rng);
    const numLayers = this.onlineNet.layers.length;

    // Zero gradient accumulators
    for (let l = 0; l < numLayers; l += 1) {
      this.optim[l].gradW.fill(0);
      this.optim[l].gradB.fill(0);
    }

    let totalLoss = 0;
    const invBatch = 1 / this.batchSize;

    for (let b = 0; b < this.batchSize; b += 1) {
      const { state, action, reward, nextState, done } = batch[b];

      // Double DQN target:
      // a* = argmax_a Q_online(s', a)
      // target = r + gamma * Q_target(s', a*) * (1 - done)
      let target = reward;
      if (!done) {
        const nextOnlineQ = this.onlineNet.predict(nextState);
        let bestNextAction = 0;
        for (let a = 1; a < nextOnlineQ.length; a += 1) {
          if (nextOnlineQ[a] > nextOnlineQ[bestNextAction]) {
            bestNextAction = a;
          }
        }
        const nextTargetQ = this.targetNet.predict(nextState);
        target += this.gamma * nextTargetQ[bestNextAction];
      }

      const { qValues, activations, preActivations } = this.onlineNet.forwardWithCache(state);
      const tdError = qValues[action] - target;
      const absErr = Math.abs(tdError);

      // Huber loss (delta = 1.0)
      if (absErr <= 1.0) {
        totalLoss += 0.5 * tdError * tdError;
      } else {
        totalLoss += absErr - 0.5;
      }

      // Gradient of Huber loss w.r.t. chosen output unit
      const dLoss = Math.max(-1.0, Math.min(1.0, tdError)) * invBatch;

      let delta = new Float64Array(this.onlineNet.layers[numLayers - 1].outDim);
      delta[action] = dLoss;

      // Backpropagate through layers
      for (let l = numLayers - 1; l >= 0; l -= 1) {
        const layer = this.onlineNet.layers[l];
        const opt = this.optim[l];
        const prevAct = activations[l];

        for (let o = 0; o < layer.outDim; o += 1) {
          const d = delta[o];
          if (d === 0) continue;
          opt.gradB[o] += d;
          const rowOffset = o * layer.inDim;
          for (let i = 0; i < layer.inDim; i += 1) {
            opt.gradW[rowOffset + i] += d * prevAct[i];
          }
        }

        if (l > 0) {
          const prevZ = preActivations[l - 1];
          const nextDelta = new Float64Array(layer.inDim);
          for (let i = 0; i < layer.inDim; i += 1) {
            if (prevZ[i] <= 0) continue; // ReLU derivative = 0 when z <= 0
            let sum = 0;
            for (let o = 0; o < layer.outDim; o += 1) {
              sum += layer.weights[o * layer.inDim + i] * delta[o];
            }
            nextDelta[i] = sum;
          }
          delta = nextDelta;
        }
      }
    }

    // Global gradient norm clipping
    let normSq = 0;
    for (let l = 0; l < numLayers; l += 1) {
      const { gradW, gradB } = this.optim[l];
      for (let i = 0; i < gradW.length; i += 1) normSq += gradW[i] * gradW[i];
      for (let i = 0; i < gradB.length; i += 1) normSq += gradB[i] * gradB[i];
    }
    const gradNorm = Math.sqrt(normSq);
    const clipScale = gradNorm > this.maxGradNorm ? this.maxGradNorm / gradNorm : 1.0;

    // Adam parameter update
    this.adamStep += 1;
    const b1Corr = 1 - Math.pow(this.beta1, this.adamStep);
    const b2Corr = 1 - Math.pow(this.beta2, this.adamStep);

    for (let l = 0; l < numLayers; l += 1) {
      const layer = this.onlineNet.layers[l];
      const opt = this.optim[l];

      for (let i = 0; i < layer.weights.length; i += 1) {
        const g = opt.gradW[i] * clipScale;
        opt.mW[i] = this.beta1 * opt.mW[i] + (1 - this.beta1) * g;
        opt.vW[i] = this.beta2 * opt.vW[i] + (1 - this.beta2) * g * g;
        const mHat = opt.mW[i] / b1Corr;
        const vHat = opt.vW[i] / b2Corr;
        layer.weights[i] -= (this.learningRate * mHat) / (Math.sqrt(vHat) + this.adamEps);
      }

      for (let i = 0; i < layer.biases.length; i += 1) {
        const g = opt.gradB[i] * clipScale;
        opt.mB[i] = this.beta1 * opt.mB[i] + (1 - this.beta1) * g;
        opt.vB[i] = this.beta2 * opt.vB[i] + (1 - this.beta2) * g * g;
        const mHat = opt.mB[i] / b1Corr;
        const vHat = opt.vB[i] / b2Corr;
        layer.biases[i] -= (this.learningRate * mHat) / (Math.sqrt(vHat) + this.adamEps);
      }
    }

    // Soft target network update
    this.targetNet.softUpdateFrom(this.onlineNet, this.tau);

    return totalLoss * invBatch;
  }
}
