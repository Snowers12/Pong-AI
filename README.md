# Pong con Node.js

Un juego clásico de **Pong** creado con **Node.js** (sin dependencias externas) para jugar directamente en tu navegador.

## Estructura del proyecto

- `server.js`: Servidor HTTP en Node.js que entrega los archivos del juego desde `public/`.
- `public/index.html`: Interfaz y tablero del juego.
- `public/style.css`: Estilos visuales estilo arcade.
- `public/game.js`: Lógica del juego en HTML5 Canvas (física, IA, modo 2 jugadores y efectos de sonido).

## Cómo ejecutarlo

1. Abre una terminal en esta carpeta.
2. Si usas `fnm`, asegúrate de tener Node.js activo en tu terminal.
3. Ejecuta:

```bash
npm start
```

4. Abre tu navegador en:

```text
http://localhost:3000
```

## Controles

- **1 Jugador (vs IA):** `W` / `S`, `↑` / `↓` o mueve el ratón sobre el tablero.
- **2 Jugadores (Local):** Jugador 1 con `W` / `S`, Jugador 2 con `↑` / `↓`.
- **Pausar / Reanudar:** `Espacio`.
- **Reiniciar partida:** `R`.
