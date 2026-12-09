import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ACTION_DIRS, OBSERVATION_SIZE } from '../public/ai-agent.js';
import { DQNAgent } from './dqn.js';
import { PongEnv } from './env.js';
import { evaluateSuite } from './evaluate.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const MODEL_OUTPUT_PATH = path.resolve(__dirname, '../public/ai-model.json');
const METRICS_OUTPUT_PATH = path.resolve(__dirname, 'training-metrics.json');

function parseArgs(argv) {
  const opts = {
    episodes: 900,
    seed: 42,
    evalEvery: 100,
  };
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--episodes' && argv[i + 1]) {
      opts.episodes = Math.max(50, Number(argv[i + 1]) || opts.episodes);
      i += 1;
    } else if (argv[i] === '--seed' && argv[i + 1]) {
      opts.seed = Number(argv[i + 1]) || opts.seed;
      i += 1;
    } else if (argv[i] === '--eval-every' && argv[i + 1]) {
      opts.evalEvery = Math.max(25, Number(argv[i + 1]) || opts.evalEvery);
      i += 1;
    }
  }
  return opts;
}

function chooseCurriculumOpponent(episode, totalEpisodes, agent, selfPlaySnapshot, rng) {
  const progress = episode / totalEpisodes;
  if (progress < 0.25) {
    return {
      label: 'normal',
      config: { type: 'heuristic', difficulty: rng() < 0.35 ? 'easy' : 'normal' },
    };
  }
  if (progress < 0.6) {
    return {
      label: 'hard',
      config: { type: 'heuristic', difficulty: rng() < 0.25 ? 'normal' : 'hard' },
    };
  }
  if (selfPlaySnapshot && rng() < 0.45) {
    return {
      label: 'self-play',
      config: { type: 'network', network: selfPlaySnapshot },
    };
  }
  return {
    label: 'hard',
    config: { type: 'heuristic', difficulty: 'hard' },
  };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const startTime = Date.now();

  const agent = new DQNAgent({
    layerSizes: [OBSERVATION_SIZE, 64, 64, ACTION_DIRS.length],
    gamma: 0.99,
    learningRate: 0.0008,
    batchSize: 64,
    replayCapacity: 50000,
    tau: 0.01,
    maxGradNorm: 5.0,
    seed: opts.seed,
  });

  const env = new PongEnv({
    frameSkip: 2,
    maxSteps: 1800,
    skipServePause: true,
    rng: agent.rng,
  });

  const epsStart = 1.0;
  const epsEnd = 0.04;
  const epsDecayEpisodes = Math.floor(opts.episodes * 0.72);

  let totalSteps = 0;
  let bestScore = -Infinity;
  let bestNetwork = agent.onlineNet.clone();
  let bestEvaluation = null;
  let selfPlaySnapshot = null;

  const episodeHistory = [];
  const evalHistory = [];

  console.log(
    `Iniciando entrenamiento Double DQN: ${opts.episodes} episodios (semilla=${opts.seed}, red=${agent.onlineNet.layerSizes.join('->')})`
  );

  for (let ep = 1; ep <= opts.episodes; ep += 1) {
    const epsilon = Math.max(
      epsEnd,
      epsStart - ((epsStart - epsEnd) * (ep - 1)) / Math.max(1, epsDecayEpisodes)
    );

    const opponent = chooseCurriculumOpponent(
      ep,
      opts.episodes,
      agent,
      selfPlaySnapshot,
      agent.rng
    );

    let obs = env.reset({ randomizeServe: true });
    let epReward = 0;
    let epHits = 0;
    let lossSum = 0;
    let lossCount = 0;
    let scoredBy = null;

    while (true) {
      const actionIdx = agent.act(obs, epsilon);
      const actionDir = ACTION_DIRS[actionIdx];
      const { obs: nextObs, reward, done, info } = env.step(actionDir, opponent.config);

      agent.remember(obs, actionIdx, reward, nextObs, done);
      obs = nextObs;
      epReward += reward;
      totalSteps += 1;
      if (info.hit) epHits += 1;
      if (info.scoredBy) scoredBy = info.scoredBy;

      if (totalSteps >= 512 && totalSteps % 2 === 0) {
        const loss = agent.trainStep();
        if (loss !== null) {
          lossSum += loss;
          lossCount += 1;
        }
      }

      if (done) break;
    }

    if (ep % 50 === 0) {
      selfPlaySnapshot = agent.onlineNet.clone();
    }

    episodeHistory.push({
      episode: ep,
      reward: Number(epReward.toFixed(3)),
      hits: epHits,
      scoredBy,
      opponent: opponent.label,
      epsilon: Number(epsilon.toFixed(3)),
      avgLoss: lossCount > 0 ? Number((lossSum / lossCount).toFixed(5)) : null,
    });

    if (ep % opts.evalEvery === 0 || ep === opts.episodes) {
      const recent = episodeHistory.slice(-opts.evalEvery);
      const avgReward = recent.reduce((acc, r) => acc + r.reward, 0) / recent.length;
      const avgHits = recent.reduce((acc, r) => acc + r.hits, 0) / recent.length;

      const suite = evaluateSuite(agent.onlineNet, { matches: 15, seed: 500 + ep });
      const easyRes = suite.find((r) => r.difficulty === 'easy');
      const normRes = suite.find((r) => r.difficulty === 'normal');
      const hardRes = suite.find((r) => r.difficulty === 'hard');

      const compositeScore =
        hardRes.winRate * 3.0 +
        normRes.winRate * 1.5 +
        easyRes.winRate * 0.5 +
        (hardRes.avgScoreFor - hardRes.avgScoreAgainst) * 0.05;

      if (compositeScore > bestScore) {
        bestScore = compositeScore;
        bestNetwork = agent.onlineNet.clone();
        bestEvaluation = suite;
      }

      evalHistory.push({
        episode: ep,
        totalSteps,
        epsilon: Number(epsilon.toFixed(3)),
        avgTrainReward: Number(avgReward.toFixed(2)),
        avgTrainHits: Number(avgHits.toFixed(2)),
        suite,
      });

      console.log(
        `[Ep ${String(ep).padStart(4)}/${opts.episodes}] eps=${epsilon.toFixed(2)} | R_prom=${avgReward.toFixed(2)} | golpes=${avgHits.toFixed(2)} | win(easy/norm/hard)=${(easyRes.winRate * 100).toFixed(0)}%/${(normRes.winRate * 100).toFixed(0)}%/${(hardRes.winRate * 100).toFixed(0)}%`
      );
    }
  }

  // Final thorough benchmark of the best checkpoint (30 matches per difficulty)
  const finalBenchmark = evaluateSuite(bestNetwork, { matches: 30, seed: 2026 });
  const durationSec = Number(((Date.now() - startTime) / 1000).toFixed(2));

  const metadata = {
    algorithm: 'Double DQN (Huber loss + Adam + Polyak target + curriculum & self-play)',
    episodes: opts.episodes,
    totalSteps,
    seed: opts.seed,
    durationSeconds: durationSec,
    trainedAt: new Date().toISOString(),
    benchmark: finalBenchmark.map((r) => ({
      difficulty: r.difficulty,
      matches: r.matches,
      winRate: Number(r.winRate.toFixed(4)),
      avgScore: `${r.avgScoreFor.toFixed(1)}-${r.avgScoreAgainst.toFixed(1)}`,
      avgHitsPerMatch: Number(r.avgHitsPerMatch.toFixed(1)),
    })),
  };

  await fs.writeFile(
    MODEL_OUTPUT_PATH,
    `${JSON.stringify(bestNetwork.toJSON(metadata), null, 2)}\n`,
    'utf8'
  );

  await fs.writeFile(
    METRICS_OUTPUT_PATH,
    `${JSON.stringify(
      {
        metadata,
        evaluations: evalHistory,
        recentEpisodes: episodeHistory.slice(-100),
      },
      null,
      2
    )}\n`,
    'utf8'
  );

  console.log(`\nEntrenamiento completado en ${durationSec}s.`);
  console.log(`Modelo guardado en: ${MODEL_OUTPUT_PATH}`);
  console.log(`Métricas guardadas en: ${METRICS_OUTPUT_PATH}`);
  console.log('\nBenchmark final (30 partidas por dificultad):');
  for (const r of finalBenchmark) {
    console.log(
      `  vs ${r.difficulty.padEnd(6)}: ${(r.winRate * 100).toFixed(1)}% victorias (${r.avgScoreFor.toFixed(1)} - ${r.avgScoreAgainst.toFixed(1)}), ${r.avgHitsPerMatch.toFixed(1)} golpes/partida`
    );
  }
}

main().catch((err) => {
  console.error('Error durante el entrenamiento:', err);
  process.exitCode = 1;
});
