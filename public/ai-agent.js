import { BALL_MAX_SPEED, HEIGHT, PADDLE_HEIGHT, WIDTH } from './physics.js';

export const OBSERVATION_SIZE = 7;
export const ACTION_DIRS = [-1, 0, 1]; // Up, Stay, Down
export const ACTION_NAMES = ['Subir', 'Quieto', 'Bajar'];

/**
 * Build a 7-element normalized observation vector from the perspective of `side`
 * ('right' or 'left'). Left-side observations are horizontally mirrored so a
 * single trained model can control either paddle symmetrically.
 */
export function buildObservation(state, side = 'right') {
  const isRight = side === 'right';
  const myPaddle = isRight ? state.rightPaddle : state.leftPaddle;
  const oppPaddle = isRight ? state.leftPaddle : state.rightPaddle;

  const myCenterY = (myPaddle.y + PADDLE_HEIGHT / 2) / HEIGHT;
  const oppCenterY = (oppPaddle.y + PADDLE_HEIGHT / 2) / HEIGHT;
  const ballX = isRight ? state.ball.x / WIDTH : 1 - state.ball.x / WIDTH;
  const ballY = state.ball.y / HEIGHT;
  const ballVx = (isRight ? state.ball.vx : -state.ball.vx) / BALL_MAX_SPEED;
  const ballVy = state.ball.vy / BALL_MAX_SPEED;
  const relativeY = ballY - myCenterY;

  return new Float64Array([
    ballX,
    ballY,
    ballVx,
    ballVy,
    myCenterY,
    oppCenterY,
    relativeY,
  ]);
}

/**
 * Lightweight Multi-Layer Perceptron (MLP) Q-Network with ReLU hidden activations
 * and linear output Q-values. Runs identically in Node.js and the browser.
 */
export class QNetwork {
  constructor(layerSizes = [OBSERVATION_SIZE, 64, 64, ACTION_DIRS.length], rng = Math.random) {
    this.layerSizes = [...layerSizes];
    this.layers = [];

    for (let i = 0; i < this.layerSizes.length - 1; i += 1) {
      const inDim = this.layerSizes[i];
      const outDim = this.layerSizes[i + 1];
      // He initialization for ReLU layers, smaller scale for output layer
      const isOutput = i === this.layerSizes.length - 2;
      const scale = isOutput ? Math.sqrt(1 / inDim) : Math.sqrt(2 / inDim);
      const weights = new Float64Array(inDim * outDim);
      const biases = new Float64Array(outDim);

      for (let w = 0; w < weights.length; w += 1) {
        // Box-Muller normal sample
        const u1 = Math.max(1e-12, rng());
        const u2 = rng();
        const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        weights[w] = z * scale;
      }

      this.layers.push({ inDim, outDim, weights, biases });
    }
  }

  /**
   * Fast inference forward pass returning raw Q-values for each action.
   */
  predict(input) {
    let current = input;
    const numLayers = this.layers.length;

    for (let l = 0; l < numLayers; l += 1) {
      const { inDim, outDim, weights, biases } = this.layers[l];
      const next = new Float64Array(outDim);
      const applyRelu = l < numLayers - 1;

      for (let o = 0; o < outDim; o += 1) {
        let sum = biases[o];
        const rowOffset = o * inDim;
        for (let i = 0; i < inDim; i += 1) {
          sum += weights[rowOffset + i] * current[i];
        }
        next[o] = applyRelu && sum < 0 ? 0 : sum;
      }
      current = next;
    }

    return current;
  }

  /**
   * Forward pass caching activations and pre-activations for backpropagation.
   */
  forwardWithCache(input) {
    const activations = [Float64Array.from(input)];
    const preActivations = [];
    let current = activations[0];
    const numLayers = this.layers.length;

    for (let l = 0; l < numLayers; l += 1) {
      const { inDim, outDim, weights, biases } = this.layers[l];
      const z = new Float64Array(outDim);
      const a = new Float64Array(outDim);
      const applyRelu = l < numLayers - 1;

      for (let o = 0; o < outDim; o += 1) {
        let sum = biases[o];
        const rowOffset = o * inDim;
        for (let i = 0; i < inDim; i += 1) {
          sum += weights[rowOffset + i] * current[i];
        }
        z[o] = sum;
        a[o] = applyRelu && sum < 0 ? 0 : sum;
      }

      preActivations.push(z);
      activations.push(a);
      current = a;
    }

    return { qValues: current, activations, preActivations };
  }

  clone() {
    const copy = new QNetwork(this.layerSizes);
    for (let l = 0; l < this.layers.length; l += 1) {
      copy.layers[l].weights.set(this.layers[l].weights);
      copy.layers[l].biases.set(this.layers[l].biases);
    }
    return copy;
  }

  copyFrom(other) {
    for (let l = 0; l < this.layers.length; l += 1) {
      this.layers[l].weights.set(other.layers[l].weights);
      this.layers[l].biases.set(other.layers[l].biases);
    }
  }

  softUpdateFrom(other, tau) {
    const oneMinusTau = 1 - tau;
    for (let l = 0; l < this.layers.length; l += 1) {
      const dstW = this.layers[l].weights;
      const srcW = other.layers[l].weights;
      for (let i = 0; i < dstW.length; i += 1) {
        dstW[i] = oneMinusTau * dstW[i] + tau * srcW[i];
      }
      const dstB = this.layers[l].biases;
      const srcB = other.layers[l].biases;
      for (let i = 0; i < dstB.length; i += 1) {
        dstB[i] = oneMinusTau * dstB[i] + tau * srcB[i];
      }
    }
  }

  toJSON(metadata = {}) {
    return {
      format: 'pong-dqn-v1',
      layerSizes: this.layerSizes,
      metadata,
      layers: this.layers.map((layer) => ({
        inDim: layer.inDim,
        outDim: layer.outDim,
        weights: Array.from(layer.weights, (v) => Number(v.toFixed(6))),
        biases: Array.from(layer.biases, (v) => Number(v.toFixed(6))),
      })),
    };
  }

  static fromJSON(json) {
    if (!json || !Array.isArray(json.layerSizes) || !Array.isArray(json.layers)) {
      throw new Error('Formato de modelo inválido.');
    }
    const net = new QNetwork(json.layerSizes);
    for (let l = 0; l < net.layers.length; l += 1) {
      const saved = json.layers[l];
      if (!saved || saved.weights.length !== net.layers[l].weights.length) {
        throw new Error(`Dimensiones incompatibles en la capa ${l}.`);
      }
      net.layers[l].weights.set(saved.weights);
      net.layers[l].biases.set(saved.biases);
    }
    return net;
  }
}

/**
 * Choose the highest-Q action for `side` using `network`.
 */
export function selectGreedyAction(network, state, side = 'right') {
  const obs = buildObservation(state, side);
  const qValues = network.predict(obs);
  let bestIdx = 0;
  for (let i = 1; i < qValues.length; i += 1) {
    if (qValues[i] > qValues[bestIdx]) {
      bestIdx = i;
    }
  }
  return {
    actionIndex: bestIdx,
    dir: ACTION_DIRS[bestIdx],
    qValues,
  };
}
