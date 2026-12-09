# Pong con Node.js + IA (Double DQN)

Un juego clásico de **Pong** creado con **Node.js** (sin dependencias externas) para jugar directamente en tu navegador, ahora equipado con una **red neuronal entrenada mediante Aprendizaje por Refuerzo (Double Deep Q-Network)** implementada desde cero en JavaScript puro.

## Estructura del proyecto

- `server.js`: Servidor HTTP en Node.js que entrega los archivos del juego desde `public/`.
- `public/index.html`: Interfaz, tablero del juego y panel de telemetría en vivo de la red neuronal.
- `public/style.css`: Estilos visuales estilo arcade.
- `public/physics.js`: Motor de física determinista compartido entre el navegador y el entorno de entrenamiento.
- `public/ai-agent.js`: Vector de observación normalizado (7 características) y red neuronal MLP (`QNetwork`) para inferencia.
- `public/ai-model.json`: Pesos entrenados del modelo DQN y metadatos de benchmark.
- `public/game.js`: Renderizado en HTML5 Canvas, sonido, controles y bucle principal (con inferencia DQN a 30 Hz).
- `ai/dqn.js`: Implementación pura en JS de Double DQN (Experience Replay, Target Network, Huber loss, Adam y gradient clipping).
- `ai/env.js`: Entorno headless (`PongEnv`) conectado directamente a `public/physics.js`.
- `ai/train.js`: Script de entrenamiento por currículo + autojuego (*self-play*) que guarda el mejor checkpoint en `public/ai-model.json`.
- `ai/evaluate.js`: Benchmark independiente contra las heurísticas `easy`, `normal` y `hard`.
- `ai/training-metrics.json`: Historial de recompensas, pérdidas y evaluaciones del entrenamiento.
- `docs/AI_TRAINING.md`: Documentación técnica completa del diseño del MDP, red neuronal, hiperparámetros y resultados.

## Cómo ejecutar el juego

1. Abre una terminal en esta carpeta (si usas `fnm`, verifica con `node -v` que Node.js esté activo).
2. Ejecuta:

```bash
npm start
```

3. Abre tu navegador en:

```text
http://localhost:3000
```

## Modos de juego y controles

- **1 Jugador (vs IA):** En **Oponente**, elige entre las heurísticas (`Fácil`, `Normal`, `Difícil`) o la **IA Entrenada (DQN)**. Controla la paleta izquierda con `W` / `S`, `↑` / `↓` o el ratón.
- **2 Jugadores (Local):** Jugador 1 con `W` / `S`, Jugador 2 con `↑` / `↓`.
- **IA Entrenada vs IA:** Modo demostración donde la **IA Entrenada (DQN)** (paleta derecha) compite en tiempo real contra el rival seleccionado (paleta izquierda).
- **Telemetría DQN:** Cuando la IA entrenada está activa, el panel inferior muestra la acción elegida y los valores Q en tiempo real (`Q(Subir)`, `Q(Quieto)`, `Q(Bajar)`).
- **Pausar / Reanudar:** `Espacio`.
- **Reiniciar partida:** `R`.

## Entrenar y evaluar la IA

Para volver a entrenar la red neuronal desde cero (por defecto 900 episodios):

```bash
npm run train
```

También puedes ajustar parámetros desde la línea de comandos:

```bash
node ai/train.js --episodes 600 --seed 123 --eval-every 50
```

Para evaluar el modelo guardado (`public/ai-model.json`) en 30 partidas completas por dificultad:

```bash
npm run eval
```

### Resultados del modelo incluido

Evaluado con `npm run eval` (30 partidas a 7 puntos por nivel):

- **vs `easy`:** `100.0%` victorias (`7.0 - 0.5` promedio, `39.0` golpes/partida)
- **vs `normal`:** `100.0%` victorias (`7.0 - 0.6` promedio, `63.8` golpes/partida)
- **vs `hard`:** `86.7%` victorias (`5.7 - 1.5` promedio, `179.4` golpes/partida)

Consulta [docs/AI_TRAINING.md](docs/AI_TRAINING.md) para ver la explicación completa del algoritmo, el diseño de recompensas y la arquitectura.
