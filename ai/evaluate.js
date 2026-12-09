import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { QNetwork, selectGreedyAction } from '../public/ai-agent.js';
import { createGameState, resetMatch, stepPhysics, WIN_SCORE } from '../public/physics.js';
import { createSeededRng } from './dqn.js';
import { FIXED_DT } from './env.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_MODEL_PATH = path.resolve(__dirname, '../public/ai-model.json');

/**
 * Evaluate a trained QNetwork playing the right paddle against a heuristic
 * opponent ('easy' | 'normal' | 'hard') over `matches` full games to WIN_SCORE.
 */
export function evaluateAgainstHeuristic(
  network,
  difficulty = 'normal',
  { matches = 20, frameSkip = 2, maxFramesPerMatch = 30000, seed = 1337 } = {}
) {
  const rng = createSeededRng(seed);
  const state = createGameState({ mode: '1p', difficulty });

  let matchWins = 0;
  let totalPointsFor = 0;
  let totalPointsAgainst = 0;
  let totalHits = 0;

  for (let m = 0; m < matches; m += 1) {
    resetMatch(state, { autoStart: true, rng });
    let frame = 0;
    let currentDir = 0;

    while (state.status === 'playing' && frame < maxFramesPerMatch) {
      if (frame % frameSkip === 0) {
        currentDir = selectGreedyAction(network, state, 'right').dir;
      }

      const events = stepPhysics(state, FIXED_DT, {
        rightDir: currentDir,
        leftControl: 'heuristic',
        rightControl: 'manual',
        leftDifficulty: difficulty,
        recordTrail: false,
        winScore: WIN_SCORE,
        rng,
      });

      if (events.hitRight) totalHits += 1;
      frame += 1;
    }

    if (state.rightScore > state.leftScore) {
      matchWins += 1;
    }
    totalPointsFor += state.rightScore;
    totalPointsAgainst += state.leftScore;
  }

  return {
    difficulty,
    matches,
    matchWins,
    winRate: matchWins / matches,
    avgScoreFor: totalPointsFor / matches,
    avgScoreAgainst: totalPointsAgainst / matches,
    avgHitsPerMatch: totalHits / matches,
  };
}

/**
 * Run benchmark suite against all three heuristic difficulties.
 */
export function evaluateSuite(network, { matches = 20, seed = 1337 } = {}) {
  return ['easy', 'normal', 'hard'].map((diff, idx) =>
    evaluateAgainstHeuristic(network, diff, { matches, seed: seed + idx * 101 })
  );
}

async function main() {
  const modelPath = process.argv[2] ? path.resolve(process.argv[2]) : DEFAULT_MODEL_PATH;
  const raw = await fs.readFile(modelPath, 'utf8');
  const json = JSON.parse(raw);
  const network = QNetwork.fromJSON(json);

  console.log(`Evaluando modelo: ${modelPath}`);
  if (json.metadata) {
    console.log(
      `Metadatos: episodios=${json.metadata.episodes ?? '?'}, pasos=${json.metadata.totalSteps ?? '?'}, entrenado=${json.metadata.trainedAt ?? '?'}`
    );
  }

  const results = evaluateSuite(network, { matches: 30, seed: 2026 });
  for (const r of results) {
    const pct = (r.winRate * 100).toFixed(1);
    console.log(
      `vs ${r.difficulty.padEnd(6)} | Victorias: ${r.matchWins}/${r.matches} (${pct}%) | Marcador prom: ${r.avgScoreFor.toFixed(1)} - ${r.avgScoreAgainst.toFixed(1)} | Golpes/partida: ${r.avgHitsPerMatch.toFixed(1)}`
    );
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  main().catch((err) => {
    console.error('Error al evaluar el modelo:', err);
    process.exitCode = 1;
  });
}
