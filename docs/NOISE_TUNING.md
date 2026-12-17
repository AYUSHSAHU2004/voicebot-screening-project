# Tuning the speech threshold against noise

Find the `vad_sot_threshold` at which music and traffic stop interrupting the bot, while your
normal voice still gets through. The values live in each scenario's YAML under `noise_handling`.

## Before you start

- Run the agent in `dev` mode and join from a LiveKit Cloud room, such as the LiveKit Agents
  Playground. Do not use `console` mode: there the microphone bypasses the room, so Krisp never
  runs (LiveKit 1.9.3 skips room audio input when the console owns the audio).
- Use the same microphone, the same speaker for the noise, about 30 cm from the microphone, and the
  same volume for every run. Music: a song with vocals, played loud. Traffic: a busy-road recording.
- Keep `vad_min_speech_ms` at 250 for all runs, so only one thing changes at a time.

## Procedure

1. In `config/scenarios/presale_config.yaml`, set `noise_handling.vad_sot_threshold` to the value
   for the run (and `noise_filter` to true or false), then start the agent:
   `.venv\Scripts\python.exe -m src.main dev`
2. Join the room. Start the noise.
3. Ask three questions that get long answers (for example "Tell me about the project's amenities").
   Stay quiet while the bot answers. Note how many answers the noise cut off.
4. Then speak three short, normal answers (for example your name, "yes", a date). Note how many the
   bot missed or had to ask again.
5. Once, while the bot is speaking, say "wait, stop" clearly. Note whether it stopped.
6. Hang up. Open `logs/<room name>.json` and copy `false_interruptions`. Look in the
   conversation history for caller turns you did not say (lyrics or noise turned into text).
7. Repeat for every row of the table.

Start with the two baseline runs (filter off), then the filter on at 0.5, 0.65 and 0.8.

**Pick** the lowest threshold where the noise cut off no answers, created no caller turns, and none
of your answers were missed. If no value manages all three, note it in PROGRESS.md and keep the
value that missed none of your answers.

## Results

| Run | Filter | `vad_sot_threshold` | Noise | Answers cut off (of 3) | `false_interruptions` | Noise turned into caller turns | Your answers missed (of 3) | "Wait, stop" worked | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | off | 0.5 | music | | | | | | |
| 2 | off | 0.5 | traffic | | | | | | |
| 3 | on | 0.5 | music | | | | | | |
| 4 | on | 0.5 | traffic | | | | | | |
| 5 | on | 0.65 | music | | | | | | |
| 6 | on | 0.65 | traffic | | | | | | |
| 7 | on | 0.8 | music | | | | | | |
| 8 | on | 0.8 | traffic | | | | | | |

Chosen value: ____ (copy it to all three scenario files).
